"""MemCloud Memory Manager: compact float32 accounting, LRU/LFU eviction, and disk spill tiering."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from threading import Lock
from typing import Any, Iterable, Literal, Optional

from app.core import settings
from app.core.exceptions import MemoryLimitExceededException
from app.domain.models import Chunk
from app.repositories.base import VectorRepository

EvictionPolicy = Literal["lru", "lfu", "none"]


def estimate_chunk_bytes(chunk: Chunk) -> int:
    """Estimate compact in-memory byte footprint (float32 payload + text + metadata)."""
    text_bytes = len(chunk.text.encode("utf-8"))
    vector_bytes = len(chunk.embedding) * 4 if chunk.embedding else 0
    meta_bytes = sum(
        len(k.encode("utf-8")) + len(v.encode("utf-8")) + 24
        for k, v in chunk.metadata.items()
    )
    return 96 + text_bytes + vector_bytes + meta_bytes


def estimate_payload_bytes(
    text: str, embedding: list[float], metadata: dict[str, str]
) -> int:
    text_bytes = len(text.encode("utf-8"))
    vector_bytes = len(embedding) * 4
    meta_bytes = sum(
        len(k.encode("utf-8")) + len(v.encode("utf-8")) + 24
        for k, v in metadata.items()
    )
    return 96 + text_bytes + vector_bytes + meta_bytes


class MemoryManager:
    """Tracks compact RAM, enforces limits, evicts cold indices, and spills cold vectors to disk."""

    def __init__(
        self,
        repository: VectorRepository,
        limit_bytes: Optional[int] = None,
        policy: Optional[str] = None,
    ) -> None:
        self.repository = repository
        self.logger = logging.getLogger(self.__class__.__name__)
        self._lock = Lock()
        self._limit_bytes: int = (
            limit_bytes if limit_bytes is not None else settings.memory_limit_bytes
        )
        self._policy: str = (policy or settings.eviction_policy).lower()
        if self._policy not in ("lru", "lfu", "none"):
            self._policy = "lru"

        self._lru_order: OrderedDict[str, float] = OrderedDict()
        self._access_counts: dict[str, int] = {}

        self.evictions_total: int = 0
        self.bytes_evicted_total: int = 0
        self.rejected_writes_total: int = 0
        self.spills_total: int = 0
        self._eviction_log: list[dict[str, Any]] = []

        self._evict_index_cb = None
        self._get_index_bytes_cb = None
        self._get_cache_bytes_cb = None
        self._clear_query_cache_cb = None

    def bind_index_hooks(
        self,
        *,
        evict_index_cb,
        get_index_bytes_cb,
        get_cache_bytes_cb,
        clear_query_cache_cb,
    ) -> None:
        self._evict_index_cb = evict_index_cb
        self._get_index_bytes_cb = get_index_bytes_cb
        self._get_cache_bytes_cb = get_cache_bytes_cb
        self._clear_query_cache_cb = clear_query_cache_cb

    @property
    def limit_bytes(self) -> int:
        with self._lock:
            return self._limit_bytes

    @property
    def policy(self) -> str:
        with self._lock:
            return self._policy

    def configure(
        self,
        *,
        limit_bytes: Optional[int] = None,
        policy: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if limit_bytes is not None:
                if limit_bytes < 1024:
                    raise ValueError("memory limit_bytes must be >= 1024")
                self._limit_bytes = limit_bytes
            if policy is not None:
                p = policy.lower().strip()
                if p not in ("lru", "lfu", "none"):
                    raise ValueError("eviction policy must be one of: lru, lfu, none")
                self._policy = p
        if self.policy != "none":
            self.enforce_budget(incoming_bytes=0)
        return self.stats()

    def record_access(self, library_id: str) -> None:
        with self._lock:
            now = time.time()
            if library_id in self._lru_order:
                self._lru_order.move_to_end(library_id)
            self._lru_order[library_id] = now
            self._access_counts[library_id] = self._access_counts.get(library_id, 0) + 1

    def remove_library(self, library_id: str) -> None:
        with self._lock:
            self._lru_order.pop(library_id, None)
            self._access_counts.pop(library_id, None)

    def reconcile_libraries(self, valid_library_ids: Iterable[str]) -> None:
        """Prune stale LRU/LFU tracking keys that are absent after a version swap."""
        valid = set(valid_library_ids)
        with self._lock:
            for lid in [k for k in self._lru_order if k not in valid]:
                self._lru_order.pop(lid, None)
            for lid in [k for k in self._access_counts if k not in valid]:
                self._access_counts.pop(lid, None)

    def _list_chunks_no_hydrate(self, library_id: str) -> list[Chunk]:
        if hasattr(self.repository, "list_chunks"):
            try:
                return self.repository.list_chunks(library_id, hydrate=False)  # type: ignore[call-arg]
            except TypeError:
                return self.repository.list_chunks(library_id)
        return []

    def _compute_data_bytes(self) -> tuple[int, int, list[dict[str, Any]]]:
        libraries = self.repository.list_libraries()
        total_compact = 0
        total_py_equiv = 0
        per_lib: list[dict[str, Any]] = []
        index_bytes_map: dict[str, int] = (
            self._get_index_bytes_cb() if self._get_index_bytes_cb else {}
        )
        with self._lock:
            access_copy = dict(self._access_counts)
            lru_copy = dict(self._lru_order)

        for lib in libraries:
            chunks = self._list_chunks_no_hydrate(lib.id)
            docs = self.repository.list_documents(lib.id)
            text_b = 0
            vec_f32_b = 0
            vec_py_b = 0
            meta_b = 0
            hot_cnt = 0
            for c in chunks:
                text_b += len(c.text.encode("utf-8"))
                if c.embedding:
                    hot_cnt += 1
                    vec_f32_b += len(c.embedding) * 4
                    vec_py_b += len(c.embedding) * 28 + 64
                meta_b += sum(
                    len(k.encode("utf-8")) + len(v.encode("utf-8")) + 24
                    for k, v in c.metadata.items()
                )
            overhead_b = 128 + len(docs) * 128 + len(chunks) * 96
            lib_compact = overhead_b + text_b + vec_f32_b + meta_b
            lib_py_equiv = (
                256 + len(docs) * 192 + len(chunks) * 192 + text_b + vec_py_b + meta_b
            )
            idx_b = index_bytes_map.get(lib.id, 0)
            total_compact += lib_compact
            total_py_equiv += lib_py_equiv
            per_lib.append(
                {
                    "library_id": lib.id,
                    "name": lib.name,
                    "documents": len(docs),
                    "chunks": len(chunks),
                    "hot_chunks": hot_cnt,
                    "spilled_chunks": len(chunks) - hot_cnt,
                    "embedding_dim": lib.embedding_dim,
                    "text_bytes": text_b,
                    "vector_bytes": vec_f32_b,
                    "vector_python_equiv_bytes": vec_py_b,
                    "metadata_bytes": meta_b,
                    "overhead_bytes": overhead_b,
                    "data_bytes": lib_compact,
                    "index_bytes": idx_b,
                    "total_bytes": lib_compact + idx_b,
                    "access_count": access_copy.get(lib.id, 0),
                    "last_accessed": lru_copy.get(lib.id),
                }
            )
        return total_compact, total_py_equiv, per_lib

    def _ordered_libraries(self, candidates: list[str]) -> list[str]:
        with self._lock:
            if self._policy == "lfu":
                ordered = sorted(
                    candidates,
                    key=lambda lid: (
                        self._access_counts.get(lid, 0),
                        self._lru_order.get(lid, 0.0),
                    ),
                )
            else:
                ordered = [lid for lid in self._lru_order if lid in candidates]
                for lid in candidates:
                    if lid not in ordered:
                        ordered.insert(0, lid)
            return ordered

    def spill_cold_vectors(self, max_chunks: int = 50) -> dict[str, Any]:
        """Spill cold library chunk vectors to compact `.f32` files on disk."""
        if not hasattr(self.repository, "spill_chunk_vector"):
            return {"spilled_count": 0, "bytes_freed": 0, "stats": self.stats()}

        libs = [lib.id for lib in self.repository.list_libraries()]
        ordered_libs = self._ordered_libraries(libs)
        spilled_count = 0
        freed_total = 0

        for lid in ordered_libs:
            if spilled_count >= max_chunks:
                break
            # Evict the library's in-RAM index first so it doesn't hold duplicate float32 copies
            if self._evict_index_cb:
                idx_freed = self._evict_index_cb(lid)
                if idx_freed > 0:
                    freed_total += idx_freed
            for c in self._list_chunks_no_hydrate(lid):
                if spilled_count >= max_chunks:
                    break
                if not c.embedding:
                    continue
                freed = self.repository.spill_chunk_vector(c.id)  # type: ignore[attr-defined]
                if freed > 0:
                    spilled_count += 1
                    freed_total += len(c.embedding) * 4 if c.embedding else 128

        if spilled_count > 0:
            evt = {
                "target": f"disk_spill:{spilled_count}_chunks",
                "policy": self.policy,
                "bytes_freed": freed_total,
                "timestamp": time.time(),
                "reason": "cold_tier_spill",
            }
            with self._lock:
                self.spills_total += spilled_count
                self.evictions_total += 1
                self.bytes_evicted_total += freed_total
                self._eviction_log = (self._eviction_log + [evt])[-50:]

        return {
            "spilled_count": spilled_count,
            "bytes_freed": freed_total,
            "stats": self.stats(),
        }

    def enforce_budget(self, incoming_bytes: int = 0) -> list[dict[str, Any]]:
        """Ensure RAM fits under budget via cache clear → index eviction → cold disk spill."""
        data_bytes, _, _ = self._compute_data_bytes()
        index_map: dict[str, int] = (
            self._get_index_bytes_cb() if self._get_index_bytes_cb else {}
        )
        index_bytes = sum(index_map.values())
        cache_bytes = self._get_cache_bytes_cb() if self._get_cache_bytes_cb else 0
        used = data_bytes + index_bytes + cache_bytes
        limit = self.limit_bytes

        if used + incoming_bytes <= limit:
            return []

        policy = self.policy
        if policy == "none":
            with self._lock:
                self.rejected_writes_total += 1
            raise MemoryLimitExceededException(incoming_bytes, used, limit)

        evicted_events: list[dict[str, Any]] = []

        # Tier 1: Drop query result cache
        if cache_bytes > 0 and self._clear_query_cache_cb:
            freed = self._clear_query_cache_cb()
            if freed > 0:
                used -= freed
                evt = {
                    "target": "query_cache",
                    "policy": policy,
                    "bytes_freed": freed,
                    "timestamp": time.time(),
                    "reason": "memory_budget_pressure",
                }
                evicted_events.append(evt)
                with self._lock:
                    self.evictions_total += 1
                    self.bytes_evicted_total += freed
                    self._eviction_log = (self._eviction_log + [evt])[-50:]

        # Tier 2: Evict cold library indices
        if used + incoming_bytes > limit and self._evict_index_cb:
            for lid in self._ordered_libraries(list(index_map.keys())):
                if used + incoming_bytes <= limit:
                    break
                if index_map.get(lid, 0) <= 0:
                    continue
                freed = self._evict_index_cb(lid)
                if freed > 0:
                    used -= freed
                    evt = {
                        "target": f"index:{lid}",
                        "library_id": lid,
                        "policy": policy,
                        "bytes_freed": freed,
                        "timestamp": time.time(),
                        "reason": "memory_budget_pressure",
                    }
                    evicted_events.append(evt)
                    with self._lock:
                        self.evictions_total += 1
                        self.bytes_evicted_total += freed
                        self._eviction_log = (self._eviction_log + [evt])[-50:]

        # Tier 3: Spill cold chunk vectors to disk (.f32 binary files)
        if used + incoming_bytes > limit and hasattr(
            self.repository, "spill_chunk_vector"
        ):
            spill_res = self.spill_cold_vectors(max_chunks=100)
            if spill_res["spilled_count"] > 0:
                evicted_events.append(
                    {
                        "target": f"disk_spill:{spill_res['spilled_count']}_chunks",
                        "policy": policy,
                        "bytes_freed": spill_res["bytes_freed"],
                        "timestamp": time.time(),
                        "reason": "memory_budget_pressure_spill",
                    }
                )

        return evicted_events

    def manual_evict(self) -> dict[str, Any]:
        evicted: list[dict[str, Any]] = []
        if self._clear_query_cache_cb:
            freed = self._clear_query_cache_cb()
            if freed > 0:
                evt = {
                    "target": "query_cache",
                    "policy": self.policy,
                    "bytes_freed": freed,
                    "timestamp": time.time(),
                    "reason": "manual_evict",
                }
                evicted.append(evt)
                with self._lock:
                    self.evictions_total += 1
                    self.bytes_evicted_total += freed
                    self._eviction_log = (self._eviction_log + [evt])[-50:]

        index_map: dict[str, int] = (
            self._get_index_bytes_cb() if self._get_index_bytes_cb else {}
        )
        if index_map and self._evict_index_cb:
            ordered = self._ordered_libraries(list(index_map.keys()))
            victim = ordered[0] if ordered else None
            if victim:
                freed = self._evict_index_cb(victim)
                if freed > 0:
                    evt = {
                        "target": f"index:{victim}",
                        "library_id": victim,
                        "policy": self.policy,
                        "bytes_freed": freed,
                        "timestamp": time.time(),
                        "reason": "manual_evict",
                    }
                    evicted.append(evt)
                    with self._lock:
                        self.evictions_total += 1
                        self.bytes_evicted_total += freed
                        self._eviction_log = (self._eviction_log + [evt])[-50:]

        return {"evicted": evicted, "stats": self.stats()}

    def stats(self) -> dict[str, Any]:
        data_bytes, py_equiv_bytes, per_lib = self._compute_data_bytes()
        index_bytes = sum(item["index_bytes"] for item in per_lib)
        cache_bytes = self._get_cache_bytes_cb() if self._get_cache_bytes_cb else 0
        total_used = data_bytes + index_bytes + cache_bytes
        spill = (
            self.repository.spill_stats()  # type: ignore[attr-defined]
            if hasattr(self.repository, "spill_stats")
            else {
                "hot_chunks": 0,
                "spilled_chunks": 0,
                "spill_bytes_on_disk": 0,
                "spill_reloads_total": 0,
            }
        )
        with self._lock:
            limit = self._limit_bytes
            policy = self._policy
            evictions = self.evictions_total
            bytes_evicted = self.bytes_evicted_total
            rejected = self.rejected_writes_total
            recent_log = list(reversed(self._eviction_log[-15:]))

        util = round((total_used / limit) * 100.0, 2) if limit > 0 else 0.0
        savings_pct = (
            round((1.0 - (data_bytes / py_equiv_bytes)) * 100.0, 1)
            if py_equiv_bytes > 0
            else 0.0
        )
        return {
            "bytes_used": total_used,
            "data_bytes": data_bytes,
            "python_equiv_data_bytes": py_equiv_bytes,
            "float32_savings_pct": max(0.0, savings_pct),
            "index_bytes": index_bytes,
            "query_cache_bytes": cache_bytes,
            "bytes_limit": limit,
            "utilization_pct": min(util, 999.9),
            "over_budget": total_used > limit,
            "policy": policy,
            "evictions_total": evictions,
            "bytes_evicted_total": bytes_evicted,
            "rejected_writes_total": rejected,
            "spill": spill,
            "libraries": per_lib,
            "recent_evictions": recent_log,
        }
