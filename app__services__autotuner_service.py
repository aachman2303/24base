"""MemCloud Self-Tuning Auto-Tuner Service."""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Optional

from app.core.constants import ALGORITHM_METRICS, DistanceMetric, IndexAlgorithm
from app.core.exceptions import ResourceNotFoundException
from app.repositories.base import VectorRepository
from app.services.benchmark_service import (
    _percentile,
    _recall_at_k,
    generate_synthetic_dataset,
)
from app.services.index_service import IndexService
from app.vector_index import (
    HAS_NUMPY,
    BinaryHammingIndex,
    KDTreeIndex,
    LinearIndex,
    LSHIndex,
    QuantizedInt8Index,
    VectorIndex,
    VectorizedFloat32Index,
)

_CANDIDATE_SPECS: list[tuple[str, str, list[str]]] = [
    ("linear", "MemCloud Python-Linear", [DistanceMetric.COSINE.value, DistanceMetric.EUCLIDEAN.value]),
    ("vectorized", "MemCloud Float32 SIMD", [DistanceMetric.COSINE.value, DistanceMetric.EUCLIDEAN.value]),
    ("quantized_int8", "MemCloud INT8 SQ8", [DistanceMetric.COSINE.value]),
    ("binary_hamming", "MemCloud 1-Bit Hamming", [DistanceMetric.COSINE.value]),
    ("lsh", "MemCloud LSH", [DistanceMetric.COSINE.value]),
    ("kdtree", "MemCloud KD-Tree", [DistanceMetric.EUCLIDEAN.value]),
    ("hnsw", "MemCloud HNSW", [DistanceMetric.COSINE.value, DistanceMetric.EUCLIDEAN.value]),
]


class AutoTunerService:
    """Benchmarks all 7 candidate indices under memory & recall constraints and picks the fastest."""

    def __init__(
        self,
        repository: VectorRepository,
        index_service: IndexService,
    ) -> None:
        self.repository = repository
        self.index_service = index_service
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _supported_metrics_for(algorithm: str) -> list[str]:
        try:
            algo_enum = IndexAlgorithm(algorithm)
            configured = ALGORITHM_METRICS.get(algo_enum)
            if configured:
                return [m.value for m in configured]
        except ValueError:
            pass
        for spec_algo, _, metrics in _CANDIDATE_SPECS:
            if spec_algo == algorithm:
                return list(metrics)
        return [DistanceMetric.COSINE.value]

    @staticmethod
    def _build_candidate_index(
        algorithm: str,
        metric: str,
        seed: int,
    ) -> VectorIndex:
        if algorithm == "linear":
            return LinearIndex(metric=metric)
        if algorithm == "vectorized":
            return VectorizedFloat32Index(metric=metric)
        if algorithm == "quantized_int8":
            return QuantizedInt8Index()
        if algorithm == "binary_hamming":
            return BinaryHammingIndex()
        if algorithm == "lsh":
            return LSHIndex(num_planes=8, num_tables=8, seed=seed, max_probe_bits=8)
        if algorithm == "kdtree":
            return KDTreeIndex()
        if algorithm == "hnsw":
            from app.vector_index.hnsw import HNSWIndex

            return HNSWIndex(metric=metric)
        raise ValueError(f"Unsupported candidate algorithm: {algorithm}")

    @staticmethod
    def _compute_truth(
        metric: str,
        vectors: list[list[float]],
        ids: list[str],
        queries: list[list[float]],
        k: int,
    ) -> list[list[str]]:
        if len(vectors) <= 1000:
            exact: VectorIndex = LinearIndex(metric=metric)
        else:
            exact = VectorizedFloat32Index(metric=metric)
        exact.build(vectors, ids)
        return [[cid for cid, _ in exact.query(q, k)] for q in queries]

    def tune(
        self,
        *,
        memory_limit_kb: float = 512.0,
        min_recall_pct: float = 95.0,
        metric: str = "cosine",
        num_vectors: int = 500,
        dim: int = 32,
        num_queries: int = 30,
        k: int = 10,
        seed: int = 42,
        library_id: Optional[str] = None,
        apply_to_library: bool = False,
    ) -> dict[str, Any]:
        req_metric = metric.lower().strip()
        if req_metric not in (
            DistanceMetric.COSINE.value,
            DistanceMetric.EUCLIDEAN.value,
        ):
            raise ValueError(f"Unsupported metric '{metric}'; must be cosine or euclidean")

        vectors: list[list[float]]
        ids: list[str]
        queries: list[list[float]]

        if library_id is not None:
            lib = self.repository.get_library(library_id)
            if lib is None:
                raise ResourceNotFoundException("Library", library_id)
            chunks = self.repository.list_chunks(library_id)
            embedded = [c for c in chunks if c.embedding]
            if len(embedded) >= 10:
                ids = [c.id for c in embedded]
                vectors = [list(c.embedding) for c in embedded]
                eff_num_vectors = len(vectors)
                eff_dim = len(vectors[0])
                eff_k = max(1, min(k, eff_num_vectors))
                rng = random.Random(seed)
                q_count = max(1, min(num_queries, eff_num_vectors))
                q_indices = rng.sample(range(eff_num_vectors), q_count)
                queries = [vectors[i] for i in q_indices]
            else:
                eff_dim = lib.embedding_dim or max(4, min(256, dim))
                eff_num_vectors = max(50, min(20000, num_vectors))
                eff_k = max(1, min(k, eff_num_vectors))
                ids, vectors, _, _, queries = generate_synthetic_dataset(
                    num_vectors=eff_num_vectors,
                    dim=eff_dim,
                    num_queries=num_queries,
                    seed=seed,
                )
        else:
            eff_dim = max(4, min(256, dim))
            eff_num_vectors = max(50, min(20000, num_vectors))
            eff_k = max(1, min(k, eff_num_vectors))
            ids, vectors, _, _, queries = generate_synthetic_dataset(
                num_vectors=eff_num_vectors,
                dim=eff_dim,
                num_queries=num_queries,
                seed=seed,
            )

        truth_by_metric: dict[str, list[list[str]]] = {}
        vec_py_bytes = eff_num_vectors * (eff_dim * 28 + 192)
        candidates: list[dict[str, Any]] = []

        for algo, engine_name, _ in _CANDIDATE_SPECS:
            supported = self._supported_metrics_for(algo)
            is_compatible = req_metric in supported
            eff_metric = req_metric if is_compatible else supported[0]

            if eff_metric not in truth_by_metric:
                truth_by_metric[eff_metric] = self._compute_truth(
                    eff_metric, vectors, ids, queries, eff_k
                )

            idx = self._build_candidate_index(algo, eff_metric, seed)
            t0 = time.perf_counter()
            idx.build(vectors, ids)
            build_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            lats_ms: list[float] = []
            preds: list[list[str]] = []
            for q in queries:
                qt0 = time.perf_counter()
                res = idx.query(q, eff_k)
                lats_ms.append((time.perf_counter() - qt0) * 1000.0)
                preds.append([cid for cid, _ in res])

            total_s = sum(lats_ms) / 1000.0
            qps = round(len(lats_ms) / total_s, 1) if total_s > 0 else 0.0
            p50_ms = _percentile(lats_ms, 50)
            p95_ms = _percentile(lats_ms, 95)

            recall_pct = _recall_at_k(truth_by_metric[eff_metric], preds)
            if algo in ("linear", "kdtree"):
                mem_bytes = vec_py_bytes + idx.estimated_bytes()
            else:
                mem_bytes = idx.estimated_bytes()
            memory_kb = round(mem_bytes / 1024.0, 2)

            backend = getattr(idx, "backend", None) or (
                "numpy-float32-simd"
                if isinstance(idx, VectorizedFloat32Index) and HAS_NUMPY
                else "pure-python"
            )

            meets_memory = memory_kb <= memory_limit_kb
            meets_recall = recall_pct >= min_recall_pct
            qualifies = is_compatible and meets_memory and meets_recall

            reasons: list[str] = []
            if not is_compatible:
                reasons.append(f"incompatible with requested metric '{req_metric}'")
            if not meets_memory:
                reasons.append(
                    f"exceeds memory limit ({memory_kb:.2f} KB > {memory_limit_kb:.2f} KB)"
                )
            if not meets_recall:
                reasons.append(
                    f"recall below target ({recall_pct:.2f}% < {min_recall_pct:.2f}%)"
                )

            candidates.append(
                {
                    "algorithm": algo,
                    "engine": engine_name,
                    "metric": eff_metric,
                    "backend": backend,
                    "build_time_ms": build_ms,
                    "latency_p50_ms": p50_ms,
                    "latency_p95_ms": p95_ms,
                    "throughput_qps": qps,
                    "memory_kb": memory_kb,
                    "recall_at_k_pct": recall_pct,
                    "meets_memory": meets_memory,
                    "meets_recall": meets_recall,
                    "qualifies": qualifies,
                    "rejection_reason": "; ".join(reasons) if reasons else None,
                }
            )

        eligible = [c for c in candidates if c["qualifies"]]
        selected: Optional[dict[str, Any]] = None
        closest_fallback: Optional[dict[str, Any]] = None
        qualified = bool(eligible)

        if eligible:
            selected = min(
                eligible,
                key=lambda c: (
                    c["latency_p50_ms"],
                    -c["throughput_qps"],
                    c["memory_kb"],
                ),
            )
        else:
            compatible = [c for c in candidates if c["metric"] == req_metric]
            if compatible:
                def _fallback_score(c: dict[str, Any]) -> tuple[float, float, float]:
                    mem_over = max(
                        0.0,
                        (c["memory_kb"] - memory_limit_kb) / max(memory_limit_kb, 1.0),
                    )
                    rec_under = max(
                        0.0,
                        (min_recall_pct - c["recall_at_k_pct"])
                        / max(min_recall_pct, 1.0),
                    )
                    return (mem_over + rec_under, c["latency_p50_ms"], c["memory_kb"])

                closest_fallback = min(compatible, key=_fallback_score)

        applied_to_library = False
        applied_library_id: Optional[str] = None
        if apply_to_library and library_id is not None and qualified and selected is not None:
            self.index_service.build_index(
                library_id, selected["algorithm"], selected["metric"]
            )
            applied_to_library = True
            applied_library_id = library_id

        if qualified and selected is not None:
            msg = (
                f"Selected {selected['engine']} ({selected['algorithm']}/{selected['metric']}): "
                f"p50={selected['latency_p50_ms']}ms, recall={selected['recall_at_k_pct']}%, "
                f"memory={selected['memory_kb']}KB."
            )
            if applied_to_library:
                msg += f" Applied to library {applied_library_id}."
        else:
            fallback_name = closest_fallback["engine"] if closest_fallback else "none"
            msg = (
                f"No metric-compatible candidate satisfied memory <= {memory_limit_kb} KB "
                f"and recall >= {min_recall_pct}%. Closest fallback: {fallback_name}."
            )

        return {
            "qualified": qualified,
            "selected": selected,
            "closest_fallback": closest_fallback,
            "applied_to_library": applied_to_library,
            "applied_library_id": applied_library_id,
            "message": msg,
            "constraints": {
                "memory_limit_kb": memory_limit_kb,
                "min_recall_pct": min_recall_pct,
                "metric": req_metric,
                "num_vectors": eff_num_vectors,
                "dim": eff_dim,
                "k": eff_k,
            },
            "candidates": candidates,
        }
