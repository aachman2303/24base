from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Iterator, Optional

from app.core import ReaderWriterLock, settings
from app.core.constants import (
    ALGORITHM_METRICS,
    DEFAULT_SEARCH_MULTIPLIER,
    MAX_SEARCH_BUFFER,
    DistanceMetric,
    IndexAlgorithm,
)
from app.core.exceptions import (
    InvalidAlgorithmException,
    InvalidMetricException,
)
from app.repositories.base import VectorRepository
from app.vector_index import (
    HAS_NUMPY,
    BinaryHammingIndex,
    InvertedMetadataIndex,
    KDTreeIndex,
    LinearIndex,
    LSHIndex,
    QuantizedInt8Index,
    VectorIndex,
    VectorizedFloat32Index,
    cosine_similarity,
    euclidean_distance,
)


class IndexService:
    def __init__(self, repository: VectorRepository) -> None:
        self.repository = repository
        self.logger = logging.getLogger(self.__class__.__name__)
        self._indices: dict[str, VectorIndex] = {}
        self._inverted: dict[str, InvertedMetadataIndex] = {}
        self._index_meta: dict[str, dict[str, Any]] = {}
        self._dirty: set[str] = set()
        self._data_version: int = 0
        self._swap_epoch: int = 0
        self._lock = ReaderWriterLock()
        self._cache_lock = Lock()
        self._tls = threading.local()

        self._query_cache: OrderedDict[str, tuple[list[tuple[str, float]], int]] = (
            OrderedDict()
        )
        self._cache_max_size: int = max(0, settings.query_cache_size)
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.rebuilds_total: int = 0
        self.last_plan: dict[str, Any] = {}

    @contextmanager
    def _read_lock(self) -> Iterator[None]:
        depth = getattr(self._tls, "read_depth", 0)
        if depth > 0:
            self._tls.read_depth = depth + 1
            try:
                yield
            finally:
                self._tls.read_depth = depth
            return
        with self._lock.read_lock():
            self._tls.read_depth = 1
            try:
                yield
            finally:
                self._tls.read_depth = 0

    def set_data_version(self, version: int) -> None:
        with self._lock.write_lock():
            self._data_version = version
            with self._cache_lock:
                self._query_cache.clear()

    def get_data_version(self) -> int:
        with self._read_lock():
            return self._data_version

    def mark_dirty(self, library_id: str) -> None:
        with self._lock.write_lock():
            self._dirty.add(library_id)
            prefix = f"{library_id}:"
            with self._cache_lock:
                for k in [key for key in self._query_cache if key.startswith(prefix)]:
                    del self._query_cache[k]

    def build_index(
        self,
        library_id: str,
        algorithm: str,
        metric: str,
        *,
        _expected_epoch: Optional[int] = None,
    ) -> None:
        algorithm = algorithm.lower().strip()
        metric = metric.lower().strip()

        if _expected_epoch is not None:
            epoch = _expected_epoch
        else:
            with self._read_lock():
                epoch = self._swap_epoch

        index = self._create_index(algorithm, metric)
        inv = InvertedMetadataIndex()

        chunks = self.repository.list_chunks(library_id)
        valid_pairs = [(c.embedding, c.id) for c in chunks if c.embedding]
        if valid_pairs:
            vectors, ids = zip(*valid_pairs)
            index.build(list(vectors), list(ids))
        else:
            index.build([], [])

        inv.rebuild([(c.id, c.metadata) for c in chunks])
        inv_stats = inv.stats()

        built_at = datetime.now(timezone.utc).isoformat()
        with self._lock.write_lock():
            if self._swap_epoch != epoch:
                self.logger.info(
                    "Skipping stale index build for library %s (epoch %d != %d)",
                    library_id,
                    epoch,
                    self._swap_epoch,
                )
                return
            self._indices[library_id] = index
            self._inverted[library_id] = inv
            self._dirty.discard(library_id)
            self.rebuilds_total += 1
            self._index_meta[library_id] = {
                "algorithm": index.kind(),
                "metric": index.metric(),
                "chunk_count": len(valid_pairs),
                "version": self._data_version,
                "last_built_at": built_at,
                "estimated_bytes": index.estimated_bytes() + inv_stats["estimated_bytes"],
                "inverted_fields": inv_stats["indexed_fields"],
                "posting_lists_count": inv_stats["posting_lists_count"],
            }
            prefix = f"{library_id}:"
            with self._cache_lock:
                for k in [key for key in self._query_cache if key.startswith(prefix)]:
                    del self._query_cache[k]

        self.logger.info(
            "Index built for library %s: algorithm=%s, metric=%s, chunks=%d, postings=%d",
            library_id,
            algorithm,
            metric,
            len(valid_pairs),
            inv_stats["posting_lists_count"],
        )

    def prepare_indices_from_chunks(
        self,
        chunks_by_lib: dict[str, list[Any]],
        index_metadata: dict[str, dict[str, str]],
        data_version: int,
    ) -> tuple[
        dict[str, VectorIndex],
        dict[str, InvertedMetadataIndex],
        dict[str, dict[str, Any]],
    ]:
        """Build all library vector and inverted indices into fresh local dicts off-lock."""
        new_indices: dict[str, VectorIndex] = {}
        new_inverted: dict[str, InvertedMetadataIndex] = {}
        new_meta: dict[str, dict[str, Any]] = {}
        built_at = datetime.now(timezone.utc).isoformat()

        for library_id, meta in index_metadata.items():
            algo = str(meta.get("algorithm", settings.default_index)).lower().strip()
            metric = str(meta.get("metric", settings.default_metric)).lower().strip()
            try:
                index = self._create_index(algo, metric)
                inv = InvertedMetadataIndex()
                chunks = chunks_by_lib.get(library_id, [])
                valid_pairs = [(c.embedding, c.id) for c in chunks if c.embedding]
                if valid_pairs:
                    vectors, ids = zip(*valid_pairs)
                    index.build(list(vectors), list(ids))
                else:
                    index.build([], [])

                inv.rebuild([(c.id, c.metadata) for c in chunks])
                inv_stats = inv.stats()

                new_indices[library_id] = index
                new_inverted[library_id] = inv
                new_meta[library_id] = {
                    "algorithm": index.kind(),
                    "metric": index.metric(),
                    "chunk_count": len(valid_pairs),
                    "version": data_version,
                    "last_built_at": built_at,
                    "estimated_bytes": index.estimated_bytes() + inv_stats["estimated_bytes"],
                    "inverted_fields": inv_stats["indexed_fields"],
                    "posting_lists_count": inv_stats["posting_lists_count"],
                }
            except Exception as exc:  # noqa: BLE001
                self.logger.error(
                    "Failed to prepare index for library %s: %s", library_id, exc
                )

        return new_indices, new_inverted, new_meta

    def swap_prepared_indices_unlocked(
        self,
        indices: dict[str, VectorIndex],
        inverted: dict[str, InvertedMetadataIndex],
        meta: dict[str, dict[str, Any]],
        data_version: int,
    ) -> None:
        """Atomically rebind live index dicts (caller must hold self._lock.write_lock())."""
        self._indices = indices
        self._inverted = inverted
        self._index_meta = meta
        self._dirty = set()
        self._data_version = data_version
        self._swap_epoch += 1
        self.rebuilds_total += len(indices)
        with self._cache_lock:
            self._query_cache.clear()

    def swap_prepared_indices(
        self,
        indices: dict[str, VectorIndex],
        inverted: dict[str, InvertedMetadataIndex],
        meta: dict[str, dict[str, Any]],
        data_version: int,
    ) -> None:
        """Atomically rebind live index dicts under write lock."""
        with self._lock.write_lock():
            self.swap_prepared_indices_unlocked(indices, inverted, meta, data_version)

    def _cache_key(
        self,
        library_id: str,
        vector: list[float],
        k: int,
        filters: Optional[dict[str, str]],
        predicates: Optional[list[dict[str, Any]]],
        filter_mode: str,
        version: int,
    ) -> str:
        rounded = [round(x, 6) for x in vector]
        raw = json.dumps(
            {
                "v": rounded,
                "k": k,
                "f": sorted((filters or {}).items()),
                "w": predicates or [],
                "fm": filter_mode,
                "dv": version,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha1(raw).hexdigest()[:16]  # noqa: S324 - cache key only
        return f"{library_id}:{digest}"

    def search_with_plan(
        self,
        library_id: str,
        vector: list[float],
        k: int,
        metadata_filters: Optional[dict[str, str]] = None,
        *,
        where: Optional[list[dict[str, Any]]] = None,
        filter_mode: str = "auto",
        use_cache: bool = True,
        served_by_node: str = "primary",
    ) -> tuple[list[tuple[str, float]], dict[str, Any]]:
        t0 = time.perf_counter()
        if k <= 0:
            return [], {
                "algorithm": "none",
                "metric": settings.default_metric,
                "backend": "none",
                "filter_mode": "none",
                "candidates_scanned": 0,
                "posting_lists_touched": 0,
                "filter_matched_count": None,
                "execution_time_ms": 0.0,
                "cache_hit": False,
                "index_rebuilt": False,
                "served_by_node": served_by_node,
                "data_version": self.get_data_version(),
                "fallback_used": False,
            }

        index, inv, rebuilt = self._get_or_rebuild_index(library_id)
        if not index:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            plan = {
                "algorithm": "none",
                "metric": settings.default_metric,
                "backend": "none",
                "filter_mode": "none",
                "candidates_scanned": 0,
                "posting_lists_touched": 0,
                "filter_matched_count": 0,
                "execution_time_ms": elapsed,
                "cache_hit": False,
                "index_rebuilt": rebuilt,
                "served_by_node": served_by_node,
                "data_version": self.get_data_version(),
                "fallback_used": False,
            }
            self.last_plan = plan
            return [], plan

        backend = (
            getattr(index, "backend", None)
            or ("numpy-float32-simd" if isinstance(index, VectorizedFloat32Index) and HAS_NUMPY else "pure-python")
        )
        version: int
        epoch: int
        with self._read_lock():
            version = self._data_version
            epoch = self._swap_epoch
        has_filters = bool(metadata_filters) or bool(where)
        eff_filter_mode = (
            "none"
            if not has_filters
            else (filter_mode if filter_mode in ("pre", "post") else "auto")
        )
        ckey = self._cache_key(
            library_id, vector, k, metadata_filters, where, eff_filter_mode, version
        )

        if use_cache and self._cache_max_size > 0 and not rebuilt:
            with self._cache_lock:
                cached = self._query_cache.get(ckey)
                if cached is not None:
                    self._query_cache.move_to_end(ckey)
                    self.cache_hits += 1
                    results, scanned = cached
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                    plan = {
                        "algorithm": index.kind(),
                        "metric": index.metric(),
                        "backend": backend,
                        "filter_mode": eff_filter_mode,
                        "candidates_scanned": scanned,
                        "posting_lists_touched": 0,
                        "filter_matched_count": len(results) if has_filters else None,
                        "execution_time_ms": elapsed,
                        "cache_hit": True,
                        "index_rebuilt": False,
                        "served_by_node": served_by_node,
                        "data_version": version,
                        "fallback_used": False,
                    }
                    self.last_plan = plan
                    return list(results), plan
                self.cache_misses += 1

        fallback_used = False
        candidates_scanned = 0
        posting_lists_touched = 0
        filter_matched_count: Optional[int] = None
        final_candidates: list[tuple[str, float]] = []

        # Use O(1) inverted posting lists when filters are present
        if has_filters and inv is not None:
            allowed_ids, posting_lists_touched = inv.filter_ids(
                exact_filters=metadata_filters, predicates=where
            )
            filter_matched_count = len(allowed_ids) if allowed_ids is not None else None

            if eff_filter_mode == "pre" or isinstance(
                index, (VectorizedFloat32Index, QuantizedInt8Index)
            ):
                if isinstance(index, VectorizedFloat32Index):
                    final_candidates = index.query_subset(vector, k, allowed_ids)
                    candidates_scanned = index.last_candidates_scanned
                    eff_filter_mode = "inverted_pre_simd"
                elif isinstance(index, QuantizedInt8Index):
                    final_candidates = index.query_subset(vector, k, allowed_ids)
                    candidates_scanned = index.last_candidates_scanned
                    eff_filter_mode = "inverted_pre_int8"
                else:
                    final_candidates, candidates_scanned = self._exact_filtered_search(
                        library_id, vector, k, allowed_ids, index.metric()
                    )
                    eff_filter_mode = "inverted_pre"
            else:
                query_k = self._calculate_query_k(k, has_filters=True)
                raw_results = index.query(vector, query_k)
                candidates_scanned = index.last_candidates_scanned
                final_candidates = [
                    (cid, score)
                    for cid, score in raw_results
                    if allowed_ids is None or cid in allowed_ids
                ]
                if len(final_candidates) < k and eff_filter_mode == "auto":
                    exact_res, exact_scanned = self._exact_filtered_search(
                        library_id, vector, k, allowed_ids, index.metric()
                    )
                    if len(exact_res) > len(final_candidates):
                        final_candidates = exact_res
                        candidates_scanned += exact_scanned
                        fallback_used = True
                        eff_filter_mode = "exact_fallback"
        else:
            raw_results = index.query(vector, k)
            candidates_scanned = index.last_candidates_scanned
            final_candidates = raw_results

        final_results = final_candidates[:k]

        if use_cache and self._cache_max_size > 0:
            with self._read_lock():
                if self._swap_epoch == epoch:
                    with self._cache_lock:
                        self._query_cache[ckey] = (final_results, candidates_scanned)
                        self._query_cache.move_to_end(ckey)
                        while len(self._query_cache) > self._cache_max_size:
                            self._query_cache.popitem(last=False)

        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        plan = {
            "algorithm": index.kind(),
            "metric": index.metric(),
            "backend": backend,
            "filter_mode": eff_filter_mode,
            "candidates_scanned": candidates_scanned,
            "posting_lists_touched": posting_lists_touched,
            "filter_matched_count": filter_matched_count,
            "execution_time_ms": elapsed,
            "cache_hit": False,
            "index_rebuilt": rebuilt,
            "served_by_node": served_by_node,
            "data_version": version,
            "fallback_used": fallback_used,
        }
        self.last_plan = plan
        return final_results, plan

    def search(
        self,
        library_id: str,
        vector: list[float],
        k: int,
        metadata_filters: Optional[dict[str, str]] = None,
        *,
        use_cache: bool = True,
    ) -> list[tuple[str, float]]:
        results, _ = self.search_with_plan(
            library_id, vector, k, metadata_filters, use_cache=use_cache
        )
        return results

    def _exact_filtered_search(
        self,
        library_id: str,
        vector: list[float],
        k: int,
        allowed_ids: Optional[set[str]],
        metric: str,
    ) -> tuple[list[tuple[str, float]], int]:
        if allowed_ids is not None and len(allowed_ids) == 0:
            return [], 0
        if allowed_ids is not None:
            chunks = []
            for cid in allowed_ids:
                c = self.repository.get_chunk(cid)
                if c and c.embedding:
                    chunks.append(c)
        else:
            chunks = [c for c in self.repository.list_chunks(library_id) if c.embedding]

        if not chunks:
            return [], 0
        dim = len(chunks[0].embedding)
        if len(vector) != dim:
            raise ValueError("Query vector dimensionality mismatch")

        scores: list[tuple[str, float]] = []
        if metric == DistanceMetric.COSINE.value:
            for c in chunks:
                scores.append((c.id, cosine_similarity(vector, c.embedding)))
        else:
            for c in chunks:
                dist = euclidean_distance(vector, c.embedding)
                scores.append((c.id, 1.0 / (1.0 + dist)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k], len(chunks)

    def get_index_info(self, library_id: str) -> dict[str, Any]:
        with self._read_lock():
            meta = self._index_meta.get(library_id)
            dirty = library_id in self._dirty
            version = self._data_version

        if not meta:
            return {
                "library_id": library_id,
                "algorithm": "none",
                "metric": settings.default_metric,
                "dirty": dirty,
                "chunk_count": 0,
                "version": version,
                "last_built_at": None,
                "estimated_bytes": 0,
                "inverted_fields": [],
                "posting_lists_count": 0,
            }
        return {"library_id": library_id, **meta, "dirty": dirty}

    def clear_index(self, library_id: str) -> None:
        with self._lock.write_lock():
            self._indices.pop(library_id, None)
            self._inverted.pop(library_id, None)
            self._index_meta.pop(library_id, None)
            self._dirty.discard(library_id)
            prefix = f"{library_id}:"
            with self._cache_lock:
                for k in [key for key in self._query_cache if key.startswith(prefix)]:
                    del self._query_cache[k]
        self.logger.info("Index cleared for library %s", library_id)

    def evict_index(self, library_id: str) -> int:
        with self._lock.write_lock():
            idx = self._indices.pop(library_id, None)
            inv = self._inverted.pop(library_id, None)
            if idx is None and inv is None:
                return 0
            freed = (idx.estimated_bytes() if idx else 0) + (
                inv.stats()["estimated_bytes"] if inv else 0
            )
            self._dirty.add(library_id)
            if library_id in self._index_meta:
                self._index_meta[library_id]["estimated_bytes"] = 0
            prefix = f"{library_id}:"
            with self._cache_lock:
                for k in [key for key in self._query_cache if key.startswith(prefix)]:
                    del self._query_cache[k]
            return freed

    def clear_all(self) -> None:
        with self._lock.write_lock():
            self._indices = {}
            self._inverted = {}
            self._index_meta = {}
            self._dirty = set()
            self._swap_epoch += 1
            with self._cache_lock:
                self._query_cache.clear()

    def clear_query_cache(self) -> int:
        with self._cache_lock:
            freed = self._estimate_query_cache_bytes_unlocked()
            self._query_cache.clear()
            return freed

    def _estimate_query_cache_bytes_unlocked(self) -> int:
        return sum(192 + len(res) * 112 for res, _ in self._query_cache.values())

    def get_query_cache_bytes(self) -> int:
        with self._cache_lock:
            return self._estimate_query_cache_bytes_unlocked()

    def get_cache_stats(self) -> dict[str, Any]:
        with self._read_lock():
            rebuilds_total = self.rebuilds_total
            with self._cache_lock:
                total = self.cache_hits + self.cache_misses
                hit_rate = round((self.cache_hits / total) * 100.0, 2) if total else 0.0
                return {
                    "entries": len(self._query_cache),
                    "max_entries": self._cache_max_size,
                    "hits": self.cache_hits,
                    "misses": self.cache_misses,
                    "hit_rate_pct": hit_rate,
                    "bytes": self._estimate_query_cache_bytes_unlocked(),
                    "rebuilds_total": rebuilds_total,
                }

    def get_index_bytes_map(self) -> dict[str, int]:
        with self._read_lock():
            out: dict[str, int] = {}
            for lid, idx in self._indices.items():
                inv = self._inverted.get(lid)
                out[lid] = idx.estimated_bytes() + (
                    inv.stats()["estimated_bytes"] if inv else 0
                )
            return out

    def get_index_metadata(self) -> dict[str, dict[str, str]]:
        with self._read_lock():
            return {
                lid: {"algorithm": m["algorithm"], "metric": m["metric"]}
                for lid, m in self._index_meta.items()
            }

    def rebuild_indices(self, metadata: dict[str, dict[str, str]]) -> None:
        for library_id, meta in metadata.items():
            try:
                self.build_index(
                    library_id,
                    meta.get("algorithm", settings.default_index),
                    meta.get("metric", settings.default_metric),
                )
            except Exception as e:
                self.logger.error(
                    "Failed to rebuild index for library %s: %s", library_id, e
                )

    @contextmanager
    def read_lock(self) -> Iterator[None]:
        with self._read_lock():
            yield

    def _create_index(self, algorithm: str, metric: str) -> VectorIndex:
        try:
            algo_enum = IndexAlgorithm(algorithm)
        except ValueError:
            raise InvalidAlgorithmException(
                algorithm, [algo.value for algo in IndexAlgorithm]
            )

        try:
            metric_enum = DistanceMetric(metric)
        except ValueError:
            supported = ALGORITHM_METRICS.get(algo_enum, [])
            supported_values = [m.value for m in supported]
            raise InvalidMetricException(algorithm, metric, supported_values)

        supported_metrics = ALGORITHM_METRICS.get(algo_enum, [])
        if metric_enum not in supported_metrics:
            supported_values = [m.value for m in supported_metrics]
            raise InvalidMetricException(algorithm, metric, supported_values)

        if algo_enum == IndexAlgorithm.LINEAR:
            return LinearIndex(metric=metric)
        if algo_enum == IndexAlgorithm.VECTORIZED:
            return VectorizedFloat32Index(metric=metric)
        if algo_enum == IndexAlgorithm.QUANTIZED_INT8:
            return QuantizedInt8Index()
        if algo_enum == IndexAlgorithm.BINARY_HAMMING:
            return BinaryHammingIndex()
        if algo_enum == IndexAlgorithm.KDTREE:
            return KDTreeIndex()
        if algo_enum == IndexAlgorithm.LSH:
            return LSHIndex()
        hnsw_enum = getattr(IndexAlgorithm, "HNSW", None)
        if hnsw_enum is not None and algo_enum == hnsw_enum:
            from app.vector_index.hnsw import HNSWIndex

            return HNSWIndex(metric=metric)
        raise InvalidAlgorithmException(
            algorithm, [algo.value for algo in IndexAlgorithm]
        )

    def _resolve_default_algo_metric(self) -> tuple[str, str]:
        algo = settings.default_index.lower().strip()
        metric = settings.default_metric.lower().strip()
        try:
            algo_enum = IndexAlgorithm(algo)
            metric_enum = DistanceMetric(metric)
            if metric_enum not in ALGORITHM_METRICS.get(algo_enum, []):
                return IndexAlgorithm.LINEAR.value, DistanceMetric.COSINE.value
            return algo_enum.value, metric_enum.value
        except ValueError:
            return IndexAlgorithm.LINEAR.value, DistanceMetric.COSINE.value

    def ensure_index_ready(self, library_id: str) -> None:
        """Ensure a library's index is built before entering a read_lock() section."""
        if getattr(self._tls, "read_depth", 0) == 0:
            self._get_or_rebuild_index(library_id)

    def _get_or_rebuild_index(
        self, library_id: str
    ) -> tuple[Optional[VectorIndex], Optional[InvertedMetadataIndex], bool]:
        with self._read_lock():
            index = self._indices.get(library_id)
            inv = self._inverted.get(library_id)
            is_dirty = library_id in self._dirty
            existing_meta = self._index_meta.get(library_id)
            epoch = self._swap_epoch

        if index is not None and inv is not None and not is_dirty:
            return index, inv, False

        if getattr(self._tls, "read_depth", 0) > 0:
            # Caller already holds read_lock(); never attempt a read->write lock upgrade.
            if index is not None and inv is not None:
                return index, inv, False
            return None, None, False

        chunks = self.repository.list_chunks(library_id)
        valid_pairs = [(c.embedding, c.id) for c in chunks if c.embedding]
        if not valid_pairs:
            if index is not None or is_dirty:
                with self._lock.write_lock():
                    if self._swap_epoch == epoch:
                        self._indices.pop(library_id, None)
                        self._inverted.pop(library_id, None)
                        self._dirty.discard(library_id)
            return None, None, is_dirty

        if existing_meta:
            algo = existing_meta.get("algorithm", settings.default_index)
            metric = existing_meta.get("metric", settings.default_metric)
        else:
            algo, metric = self._resolve_default_algo_metric()

        self.build_index(library_id, algo, metric, _expected_epoch=epoch)
        with self._read_lock():
            return self._indices.get(library_id), self._inverted.get(library_id), True

    def _calculate_query_k(self, k: int, has_filters: bool = False) -> int:
        multiplier = (
            DEFAULT_SEARCH_MULTIPLIER * 2 if has_filters else DEFAULT_SEARCH_MULTIPLIER
        )
        buffer = MAX_SEARCH_BUFFER * 2 if has_filters else MAX_SEARCH_BUFFER
        return max(k, min(k * multiplier, k + buffer))
