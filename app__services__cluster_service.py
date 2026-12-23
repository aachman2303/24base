"""MemCloud Distributed Read Replica Simulator (in-process multi-node topology)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Optional

from app.core import settings
from app.core.exceptions import ReplicaUnavailableException
from app.repositories.memory import InMemoryRepository
from app.services.index_service import IndexService


@dataclass
class ReplicaNode:
    """Represents a single node (primary or read replica) in the MemCloud cluster."""

    node_id: str
    role: str  # "primary" | "replica"
    repository: InMemoryRepository
    index_service: IndexService
    status: str = "healthy"  # "healthy" | "lagging" | "down"
    version: int = 0
    served_reads: int = 0
    total_latency_ms: float = 0.0
    last_synced_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def avg_latency_ms(self) -> float:
        if self.served_reads == 0:
            return 0.0
        return round(self.total_latency_ms / self.served_reads, 3)

    def memory_bytes(self) -> int:
        idx_bytes = sum(self.index_service.get_index_bytes_map().values())
        chunk_bytes = 0
        for lib in self.repository.list_libraries():
            for c in self.repository.list_chunks(lib.id):
                chunk_bytes += len(c.text.encode("utf-8")) + len(c.embedding) * 28 + 256
        return idx_bytes + chunk_bytes

    def to_dict(self, primary_version: int) -> dict[str, Any]:
        lag_versions = max(0, primary_version - self.version)
        return {
            "node_id": self.node_id,
            "role": self.role,
            "status": self.status,
            "version": self.version,
            "lag_versions": lag_versions,
            "served_reads": self.served_reads,
            "avg_latency_ms": self.avg_latency_ms,
            "memory_bytes": self.memory_bytes(),
            "last_synced_at": self.last_synced_at,
        }


class ClusterService:
    """Manages a primary + N simulated read replicas with routing & fault injection."""

    def __init__(
        self,
        primary_repo: InMemoryRepository,
        primary_index: IndexService,
        replica_count: Optional[int] = None,
    ) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)
        self._lock = Lock()
        self._rr_cursor = 0
        self._replication_mode: str = settings.replication_mode
        self._replication_lag_ms: int = settings.replication_lag_ms
        self._primary_version: int = 0

        self.primary = ReplicaNode(
            node_id="primary",
            role="primary",
            repository=primary_repo,
            index_service=primary_index,
            status="healthy",
            version=0,
        )

        count = (
            replica_count if replica_count is not None else settings.replica_count
        )
        self.replicas: dict[str, ReplicaNode] = {}
        for i in range(1, max(1, count) + 1):
            nid = f"replica-{i}"
            rep_repo = InMemoryRepository()
            rep_index = IndexService(rep_repo)
            self.replicas[nid] = ReplicaNode(
                node_id=nid,
                role="replica",
                repository=rep_repo,
                index_service=rep_index,
                status="healthy",
                version=0,
            )

    def configure_replication(
        self,
        *,
        mode: Optional[str] = None,
        lag_ms: Optional[int] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if mode is not None:
                m = mode.lower().strip()
                if m not in ("sync", "async"):
                    raise ValueError("replication mode must be 'sync' or 'async'")
                self._replication_mode = m
            if lag_ms is not None:
                if lag_ms < 0 or lag_ms > 10000:
                    raise ValueError("replication lag_ms must be between 0 and 10000")
                self._replication_lag_ms = lag_ms
        return self.topology()

    def on_primary_commit(self, version: int) -> None:
        """Called whenever primary commits or reloads a dataset version."""
        with self._lock:
            self._primary_version = version
            self.primary.version = version
            self.primary.last_synced_at = datetime.now(timezone.utc).isoformat()
            mode = self._replication_mode

        if mode == "sync":
            self.sync_all()
        else:
            # Async mode marks healthy replicas lagging until synced
            with self._lock:
                for node in self.replicas.values():
                    if node.status == "healthy":
                        node.status = "lagging"

    def _sync_node(self, node: ReplicaNode) -> None:
        snap = self.primary.repository.snapshot()
        idx_meta = self.primary.index_service.get_index_metadata()
        target_version = self.primary.version
        clean_idx = {
            lid: {"algorithm": m["algorithm"], "metric": m["metric"]}
            for lid, m in idx_meta.items()
        }
        if hasattr(node.repository, "prepare_snapshot") and hasattr(
            node.repository, "swap_prepared_unlocked"
        ):
            new_libs, new_docs, new_chunks = node.repository.prepare_snapshot(snap)
            doc_to_lib = {doc.id: doc.library_id for doc in new_docs.values()}
            chunks_by_lib: dict[str, list[Any]] = {}
            for chunk in new_chunks.values():
                lid = doc_to_lib.get(chunk.document_id)
                if lid is not None:
                    chunks_by_lib.setdefault(lid, []).append(chunk)

            new_indices, new_inverted, new_meta = (
                node.index_service.prepare_indices_from_chunks(
                    chunks_by_lib, clean_idx, target_version
                )
            )
            with node.index_service._lock.write_lock():
                with node.repository._rw.write_lock():
                    node.index_service.swap_prepared_indices_unlocked(
                        new_indices, new_inverted, new_meta, target_version
                    )
                    node.repository.swap_prepared_unlocked(
                        new_libs, new_docs, new_chunks
                    )
        else:
            node.repository.load_snapshot(snap)
            node.index_service.clear_all()
            node.index_service.set_data_version(target_version)
            node.index_service.rebuild_indices(clean_idx)
        node.version = target_version
        node.status = "healthy"
        node.last_synced_at = datetime.now(timezone.utc).isoformat()

    def sync_all(self) -> dict[str, Any]:
        """Synchronize all non-down replicas to the primary's latest snapshot."""
        synced: list[str] = []
        skipped: list[str] = []
        for nid, node in self.replicas.items():
            if node.status == "down":
                skipped.append(nid)
                continue
            self._sync_node(node)
            synced.append(nid)
        return {
            "synced": synced,
            "skipped_down": skipped,
            "primary_version": self.primary.version,
        }

    def set_replica_state(self, node_id: str, action: str) -> dict[str, Any]:
        """Simulate crashing (`stop`) or restarting (`start`/`restart`) a replica node."""
        if node_id not in self.replicas:
            raise KeyError(f"Unknown replica node: {node_id}")
        node = self.replicas[node_id]
        act = action.lower().strip()
        if act == "stop":
            node.status = "down"
            node.repository.clear()
            node.index_service.clear_all()
            node.version = 0
        elif act in ("start", "restart"):
            self._sync_node(node)
        else:
            raise ValueError("action must be 'stop', 'start', or 'restart'")
        return node.to_dict(self.primary.version)

    def select_node(
        self,
        routing: str = "round_robin",
        min_version: Optional[int] = None,
    ) -> ReplicaNode:
        """Select a serving node according to routing strategy and read consistency."""
        with self._lock:
            if routing == "primary_only":
                if self.primary.status == "down":
                    raise ReplicaUnavailableException("Primary node is down")
                return self.primary

            available_replicas = [
                n for n in self.replicas.values() if n.status != "down"
            ]
            if min_version is not None:
                available_replicas = [
                    n for n in available_replicas if n.version >= min_version
                ]
            elif routing == "version_pinned":
                available_replicas = [
                    n
                    for n in available_replicas
                    if n.version >= self.primary.version
                ]

            if not available_replicas:
                # Fall back to primary for guaranteed consistency
                if self.primary.status == "down":
                    raise ReplicaUnavailableException(
                        "No healthy replica or primary satisfies read consistency"
                    )
                return self.primary

            if routing == "least_loaded":
                return min(available_replicas, key=lambda n: n.served_reads)

            # round_robin / version_pinned (across up-to-date replicas)
            node = available_replicas[self._rr_cursor % len(available_replicas)]
            self._rr_cursor += 1
            return node

    def record_read(self, node: ReplicaNode, latency_ms: float) -> None:
        with self._lock:
            node.served_reads += 1
            node.total_latency_ms += latency_ms

    def aggregate_cache_stats(self) -> dict[str, Any]:
        """Aggregate query cache telemetry across primary and all active replicas."""
        all_nodes = [self.primary, *self.replicas.values()]
        entries = 0
        hits = 0
        misses = 0
        total_bytes = 0
        rebuilds = 0
        max_entries = 0
        for node in all_nodes:
            cs = node.index_service.get_cache_stats()
            entries += int(cs.get("entries", 0))
            hits += int(cs.get("hits", 0))
            misses += int(cs.get("misses", 0))
            total_bytes += int(cs.get("bytes", 0))
            rebuilds += int(cs.get("rebuilds_total", 0))
            max_entries = max(max_entries, int(cs.get("max_entries", 0)))
        total_lookups = hits + misses
        hit_rate = round((hits / total_lookups) * 100.0, 2) if total_lookups else 0.0
        return {
            "entries": entries,
            "max_entries": max_entries,
            "hits": hits,
            "misses": misses,
            "hit_rate_pct": hit_rate,
            "bytes": total_bytes,
            "rebuilds_total": rebuilds,
        }

    def topology(self) -> dict[str, Any]:
        with self._lock:
            primary_ver = self.primary.version
            mode = self._replication_mode
            lag_ms = self._replication_lag_ms
        nodes = [self.primary.to_dict(primary_ver)] + [
            r.to_dict(primary_ver) for r in self.replicas.values()
        ]
        healthy_replicas = sum(
            1 for r in self.replicas.values() if r.status == "healthy"
        )
        return {
            "replication_mode": mode,
            "replication_lag_ms": lag_ms,
            "primary_version": primary_ver,
            "healthy_replicas": healthy_replicas,
            "total_replicas": len(self.replicas),
            "total_reads_served": sum(n["served_reads"] for n in nodes),
            "nodes": nodes,
        }
