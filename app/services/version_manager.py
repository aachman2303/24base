"""MemCloud Version Manager: immutable versioned datasets, checksums, and atomic reload."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Optional

from app.core import settings
from app.core.exceptions import ChecksumMismatchException, ResourceNotFoundException
from app.repositories.base import VectorRepository
from app.services.index_service import IndexService

if TYPE_CHECKING:
    from app.services.memory_manager import MemoryManager


def _canonical_sha256(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 checksum over the canonical dataset JSON."""
    core = {
        "libraries": payload.get("libraries", []),
        "documents": payload.get("documents", []),
        "chunks": payload.get("chunks", []),
        "indices": payload.get("indices", {}),
    }
    encoded = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically using temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(data, indent=2, sort_keys=True)
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


class VersionManager:
    """Manages immutable dataset versions, atomic blue/green reload, and restart recovery."""

    def __init__(
        self,
        repository: VectorRepository,
        index_service: IndexService,
        versions_dir: Optional[Path] = None,
        memory_manager: Optional[MemoryManager] = None,
    ) -> None:
        self.repository = repository
        self.index_service = index_service
        self.memory_manager = memory_manager
        self.versions_dir = (versions_dir or (settings.data_dir / "versions")).resolve()
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(self.__class__.__name__)
        self._lock = Lock()
        self._reload_lock = Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="memcloud-version-cow"
        )
        self._current_version: int = 0
        self._manifest: list[dict[str, Any]] = []
        self._event_log: list[dict[str, Any]] = []
        self._on_version_commit_cb = None
        self._load_existing_manifest()

    def bind_commit_callback(self, cb) -> None:
        self._on_version_commit_cb = cb

    def _load_existing_manifest(self) -> None:
        """Scan persisted version files on startup so restarts retain version history."""
        files = sorted(
            self.versions_dir.glob("v*.json"),
            key=lambda p: self._parse_version_num(p.stem),
        )
        entries: list[dict[str, Any]] = []
        for fp in files:
            ver = self._parse_version_num(fp.stem)
            if ver <= 0:
                continue
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                entries.append(
                    {
                        "version": ver,
                        "label": raw.get("label", f"v{ver}"),
                        "created_at": raw.get("created_at", ""),
                        "checksum_sha256": raw.get("checksum_sha256", ""),
                        "parent_version": raw.get("parent_version"),
                        "counts": raw.get(
                            "counts",
                            {
                                "libraries": len(raw.get("libraries", [])),
                                "documents": len(raw.get("documents", [])),
                                "chunks": len(raw.get("chunks", [])),
                                "indices": len(raw.get("indices", {})),
                            },
                        ),
                        "size_bytes": fp.stat().st_size,
                        "path": str(fp),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(f"Skipping unreadable version file {fp}: {exc}")
        self._manifest = entries
        self._current_version = 0

    @staticmethod
    def _parse_version_num(stem: str) -> int:
        if stem.startswith("v") and stem[1:].isdigit():
            return int(stem[1:])
        return -1

    @property
    def current_version(self) -> int:
        with self._lock:
            return self._current_version

    def _record_event(self, kind: str, detail: str, **extra: Any) -> None:
        event = {
            "kind": kind,
            "detail": detail,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **extra,
        }
        with self._lock:
            self._event_log = (self._event_log + [event])[-100:]

    def list_events(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            return list(reversed(self._event_log[-limit:]))

    def list_versions(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(reversed(self._manifest))

    def get_version_path(self, version: int) -> Path:
        path = (self.versions_dir / f"v{version}.json").resolve()
        if path.parent != self.versions_dir:
            raise ResourceNotFoundException("Version", str(version))
        if not path.exists():
            raise ResourceNotFoundException("Version", f"v{version}")
        return path

    def commit(self, label: Optional[str] = None) -> dict[str, Any]:
        """Persist current live state as a new immutable version with SHA-256 checksum."""
        snap = self.repository.snapshot()
        index_meta = self.index_service.get_index_metadata()
        # Strip runtime-only fields before persisting index definitions
        clean_indices = {
            lid: {"algorithm": m["algorithm"], "metric": m["metric"]}
            for lid, m in index_meta.items()
        }

        with self._lock:
            next_version = (
                max((m["version"] for m in self._manifest), default=0) + 1
            )
            parent_version = self._current_version if self._current_version > 0 else None

        created_at = datetime.now(timezone.utc).isoformat()
        payload: dict[str, Any] = {
            "version": next_version,
            "label": (label or f"snapshot-v{next_version}").strip()
            or f"snapshot-v{next_version}",
            "parent_version": parent_version,
            "created_at": created_at,
            "libraries": snap.get("libraries", []),
            "documents": snap.get("documents", []),
            "chunks": snap.get("chunks", []),
            "indices": clean_indices,
        }
        checksum = _canonical_sha256(payload)
        payload["checksum_sha256"] = checksum
        payload["counts"] = {
            "libraries": len(payload["libraries"]),
            "documents": len(payload["documents"]),
            "chunks": len(payload["chunks"]),
            "indices": len(clean_indices),
        }

        target = self.versions_dir / f"v{next_version}.json"
        atomic_write_json(target, payload)

        meta = {
            "version": next_version,
            "label": payload["label"],
            "created_at": created_at,
            "checksum_sha256": checksum,
            "parent_version": parent_version,
            "counts": payload["counts"],
            "size_bytes": target.stat().st_size,
            "path": str(target),
        }
        with self._lock:
            self._manifest.append(meta)
            self._current_version = next_version

        self.index_service.set_data_version(next_version)
        self._record_event(
            "version_commit",
            f"Committed v{next_version} ({payload['label']})",
            version=next_version,
            checksum=checksum[:12],
            counts=payload["counts"],
        )
        if self._on_version_commit_cb:
            self._on_version_commit_cb(next_version)

        self.logger.info(f"Committed version v{next_version} sha256={checksum[:12]}")
        return meta

    def verify_version(self, version: int) -> dict[str, Any]:
        """Verify SHA-256 checksum of a persisted version file."""
        path = self.get_version_path(version)
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = payload.get("checksum_sha256", "")
        actual = _canonical_sha256(payload)
        valid = bool(expected) and expected == actual
        return {
            "version": version,
            "valid": valid,
            "expected_checksum": expected,
            "actual_checksum": actual,
            "size_bytes": path.stat().st_size,
        }

    def diff_versions(self, from_version: int, to_version: int) -> dict[str, Any]:
        """Compute Git-style added/removed/modified diff between two committed versions."""
        p_from = self.get_version_path(from_version)
        p_to = self.get_version_path(to_version)
        a = json.loads(p_from.read_text(encoding="utf-8"))
        b = json.loads(p_to.read_text(encoding="utf-8"))

        def _diff_entities(key: str, label_field: str) -> dict[str, Any]:
            map_a = {item["id"]: item for item in a.get(key, [])}
            map_b = {item["id"]: item for item in b.get(key, [])}
            added = [
                {"id": cid[:8], "label": str(map_b[cid].get(label_field, ""))[:60]}
                for cid in map_b
                if cid not in map_a
            ]
            removed = [
                {"id": cid[:8], "label": str(map_a[cid].get(label_field, ""))[:60]}
                for cid in map_a
                if cid not in map_b
            ]
            modified = [
                {"id": cid[:8], "label": str(map_b[cid].get(label_field, ""))[:60]}
                for cid in map_a
                if cid in map_b and map_a[cid] != map_b[cid]
            ]
            return {
                "added_count": len(added),
                "removed_count": len(removed),
                "modified_count": len(modified),
                "added_sample": added[:8],
                "removed_sample": removed[:8],
                "modified_sample": modified[:8],
            }

        return {
            "from_version": from_version,
            "to_version": to_version,
            "from_checksum": a.get("checksum_sha256", "")[:16],
            "to_checksum": b.get("checksum_sha256", "")[:16],
            "libraries": _diff_entities("libraries", "name"),
            "documents": _diff_entities("documents", "title"),
            "chunks": _diff_entities("chunks", "text"),
        }

    def tamper_demo(self, version: int) -> dict[str, Any]:
        """Safely demonstrate 1-byte bitflip tamper detection on an isolated copy (never mutates original)."""
        path = self.get_version_path(version)
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = payload.get("checksum_sha256", "")

        # Flip 1 character in a copy without touching the committed version file on disk
        tampered = json.loads(json.dumps(payload))
        target_desc = "index metadata"
        if tampered.get("chunks"):
            orig_txt = tampered["chunks"][0]["text"]
            flipped_ch = "X" if (not orig_txt or orig_txt[0] != "X") else "Y"
            tampered["chunks"][0]["text"] = flipped_ch + orig_txt[1:]
            target_desc = f"chunk {tampered['chunks'][0]['id'][:8]} (flipped 1st char)"
        elif tampered.get("libraries"):
            orig_n = tampered["libraries"][0]["name"]
            tampered["libraries"][0]["name"] = orig_n + "!"
            target_desc = f"library {tampered['libraries'][0]['id'][:8]} (appended '!')"
        else:
            tampered["indices"]["_bitflip"] = {"algorithm": "corrupt", "metric": "none"}

        actual = _canonical_sha256(tampered)
        caught = expected != actual
        self._record_event(
            "tamper_demo",
            f"1-byte bitflip on v{version} copy caught by SHA-256 ({caught})",
            version=version,
            caught=caught,
        )
        return {
            "version": version,
            "target_modified": target_desc,
            "original_intact": True,
            "tamper_detected": caught,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "http_status_on_reload": 409 if caught else 200,
        }

    def _apply_cow_reload(
        self,
        version: int,
        payload: dict[str, Any],
    ) -> dict[str, dict[str, str]]:
        """Build staged repository & index structures off-lock and swap pointers atomically."""
        index_meta = payload.get("indices", {})
        with self._reload_lock:
            valid_lib_ids: set[str]
            if hasattr(self.repository, "prepare_snapshot") and hasattr(
                self.repository, "swap_prepared"
            ):
                new_libs, new_docs, new_chunks = self.repository.prepare_snapshot(  # type: ignore[attr-defined]
                    payload
                )
                doc_to_lib = {doc.id: doc.library_id for doc in new_docs.values()}
                chunks_by_lib: dict[str, list[Any]] = {}
                for chunk in new_chunks.values():
                    lid = doc_to_lib.get(chunk.document_id)
                    if lid is not None:
                        chunks_by_lib.setdefault(lid, []).append(chunk)

                new_indices, new_inverted, new_meta = (
                    self.index_service.prepare_indices_from_chunks(
                        chunks_by_lib, index_meta, version
                    )
                )
                if hasattr(self.repository, "_rw") and hasattr(
                    self.repository, "swap_prepared_unlocked"
                ):
                    with self.index_service._lock.write_lock():
                        with self.repository._rw.write_lock():  # type: ignore[attr-defined]
                            self.index_service.swap_prepared_indices_unlocked(
                                new_indices, new_inverted, new_meta, version
                            )
                            self.repository.swap_prepared_unlocked(  # type: ignore[attr-defined]
                                new_libs, new_docs, new_chunks
                            )
                else:
                    self.index_service.swap_prepared_indices(
                        new_indices, new_inverted, new_meta, version
                    )
                    self.repository.swap_prepared(  # type: ignore[attr-defined]
                        new_libs, new_docs, new_chunks
                    )
                valid_lib_ids = set(new_libs.keys())
            else:
                self.repository.load_snapshot(payload)
                self.index_service.clear_all()
                self.index_service.set_data_version(version)
                self.index_service.rebuild_indices(index_meta)
                valid_lib_ids = {lib.id for lib in self.repository.list_libraries()}

            if self.memory_manager is not None:
                self.memory_manager.reconcile_libraries(valid_lib_ids)

            with self._lock:
                self._current_version = version

        return index_meta

    def reload(self, version: int) -> dict[str, Any]:
        """Atomically reload a version into memory after checksum verification."""
        started = time.perf_counter()
        path = self.get_version_path(version)
        payload = json.loads(path.read_text(encoding="utf-8"))

        expected = payload.get("checksum_sha256", "")
        actual = _canonical_sha256(payload)
        if expected and expected != actual:
            raise ChecksumMismatchException(expected, actual, f"v{version}")

        index_meta = self._apply_cow_reload(version, payload)

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self._record_event(
            "version_reload",
            f"Atomically reloaded v{version} in {elapsed_ms} ms",
            version=version,
            reload_ms=elapsed_ms,
        )
        if self._on_version_commit_cb:
            self._on_version_commit_cb(version)

        return {
            "status": "reloaded",
            "version": version,
            "checksum_verified": bool(expected),
            "checksum_sha256": actual,
            "reload_time_ms": elapsed_ms,
            "counts": {
                "libraries": len(payload.get("libraries", [])),
                "documents": len(payload.get("documents", [])),
                "chunks": len(payload.get("chunks", [])),
                "indices": len(index_meta),
            },
        }

    def reload_async(self, version: int) -> Future[dict[str, Any]]:
        """Build version state off-lock in a background thread and swap atomically."""
        return self._executor.submit(self.reload, version)

    def autoload_latest(self) -> Optional[dict[str, Any]]:
        """Verify and atomically load the latest valid persisted version from versions_dir."""
        if not self.versions_dir.exists():
            return None

        candidates = sorted(
            self.versions_dir.glob("v*.json"),
            key=lambda p: self._parse_version_num(p.stem),
            reverse=True,
        )
        for fp in candidates:
            ver = self._parse_version_num(fp.stem)
            if ver <= 0:
                continue
            started = time.perf_counter()
            try:
                payload = json.loads(fp.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Version payload must be a JSON object")
                expected = payload.get("checksum_sha256")
                actual = _canonical_sha256(payload)
                if not isinstance(expected, str) or not expected or expected != actual:
                    self.logger.warning(
                        "Skipping invalid/tampered version file %s during startup autoload",
                        fp,
                    )
                    continue
                index_meta = self._apply_cow_reload(ver, payload)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning(
                    "Skipping unreadable/corrupted version file %s during startup autoload: %s",
                    fp,
                    exc,
                )
                continue

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            self._record_event(
                "version_autoload",
                f"Auto-loaded v{ver} on startup in {elapsed_ms} ms",
                version=ver,
                reload_ms=elapsed_ms,
            )
            if self._on_version_commit_cb:
                self._on_version_commit_cb(ver)

            self.logger.info(
                "Auto-loaded version v%d from %s in %.3f ms", ver, fp, elapsed_ms
            )
            return {
                "status": "autoloaded",
                "version": ver,
                "checksum_verified": True,
                "checksum_sha256": actual,
                "reload_time_ms": elapsed_ms,
                "counts": {
                    "libraries": len(payload.get("libraries", [])),
                    "documents": len(payload.get("documents", [])),
                    "chunks": len(payload.get("chunks", [])),
                    "indices": len(index_meta),
                },
            }

        return None

    def simulate_restart(
        self,
        probe_library_id: Optional[str] = None,
        probe_vector: Optional[list[float]] = None,
        probe_k: int = 5,
    ) -> dict[str, Any]:
        """Simulate a full node crash/restart and prove consistent reads after recovery."""
        if self.current_version == 0:
            # Ensure at least one durable version exists before wiping memory
            self.commit(label="auto-pre-restart")
        target_version = self.current_version

        # Capture pre-restart baseline query if a library exists
        before_ids: Optional[list[str]] = None
        if probe_library_id is None:
            libs = self.repository.list_libraries()
            for lib in libs:
                chunks = self.repository.list_chunks(lib.id)
                if chunks:
                    probe_library_id = lib.id
                    probe_vector = list(chunks[0].embedding)
                    break
        elif probe_vector is None:
            chunks = self.repository.list_chunks(probe_library_id)
            if chunks:
                probe_vector = list(chunks[0].embedding)

        if probe_library_id and probe_vector:
            res_before = self.index_service.search(
                probe_library_id, probe_vector, probe_k, use_cache=False
            )
            before_ids = [cid for cid, _ in res_before]

        # Phase 1: Wipe all in-memory state (simulates crash / OOM restart)
        t0 = time.perf_counter()
        if hasattr(self.repository, "clear"):
            self.repository.clear()
        self.index_service.clear_all()
        wiped_counts = (
            self.repository.counts()
            if hasattr(self.repository, "counts")
            else {"libraries": 0, "documents": 0, "chunks": 0}
        )

        # Phase 2: Recover from durable immutable version file with SHA-256 verification
        recovery = self.reload(target_version)
        recovery_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # Phase 3: Verify identical search results post-recovery
        after_ids: Optional[list[str]] = None
        consistent: Optional[bool] = None
        if probe_library_id and probe_vector:
            res_after = self.index_service.search(
                probe_library_id, probe_vector, probe_k, use_cache=False
            )
            after_ids = [cid for cid, _ in res_after]
            consistent = before_ids == after_ids

        self._record_event(
            "node_restart",
            f"Simulated restart recovered v{target_version} in {recovery_ms} ms "
            f"(consistent={consistent})",
            version=target_version,
            recovery_ms=recovery_ms,
            consistent=consistent,
        )
        return {
            "status": "recovered",
            "recovered_version": target_version,
            "checksum_verified": recovery["checksum_verified"],
            "checksum_sha256": recovery["checksum_sha256"],
            "wiped_counts_during_crash": wiped_counts,
            "restored_counts": recovery["counts"],
            "recovery_time_ms": recovery_ms,
            "consistency_check": {
                "checked": before_ids is not None,
                "consistent": consistent,
                "probe_library_id": probe_library_id,
                "top_k_before": before_ids,
                "top_k_after": after_ids,
            },
        }
