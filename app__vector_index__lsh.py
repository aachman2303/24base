"""LSH (Locality Sensitive Hashing) index implementation for cosine similarity."""

from __future__ import annotations

import math
import random
from typing import Any, Optional

from app.core import settings
from app.core.constants import DistanceMetric, IndexAlgorithm
from app.vector_index.base import VectorIndex, cosine_similarity

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - stdlib fallback
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False


class LSHIndex(VectorIndex):
    """LSH index using random hyperplanes and multi-probe for cosine similarity."""

    def __init__(
        self,
        num_planes: Optional[int] = None,
        num_tables: Optional[int] = None,
        seed: Optional[int] = None,
        max_probe_bits: Optional[int] = None,
    ) -> None:
        # Resolve dynamically at instantiation time so runtime settings overrides apply.
        self._num_planes = (
            num_planes if num_planes is not None else settings.lsh_num_planes
        )
        self._num_tables = (
            num_tables if num_tables is not None else settings.lsh_num_tables
        )
        self._seed = seed if seed is not None else settings.lsh_seed
        self._max_probe_bits = (
            max_probe_bits
            if max_probe_bits is not None
            else settings.lsh_max_probe_bits
        )

        self._ids: list[str] = []
        self._id_to_row: dict[str, int] = {}
        self._dim: int = 0
        self._count: int = 0

        # Compact float32 NumPy storage (stored once, referenced by row index across tables)
        self._normed: Any = None  # np.ndarray (N, D) float32
        self._planes_np: Any = None  # np.ndarray (T, P, D) float32
        self._bit_weights: Any = None  # np.ndarray (P,) int64 when P <= 62
        self._tables: list[dict[int, list[int]]] = []

        # Pure-Python fallback storage
        self._vectors_py: list[list[float]] = []
        self._planes_py: list[list[list[float]]] = []

        self.last_candidates_scanned = 0
        self.backend = "numpy-lsh-multiprobe" if HAS_NUMPY else "pure-python-lsh"

    def _hash_py(self, vec: list[float], planes: list[list[float]]) -> int:
        """Compute bitwise hyperplane signature for a vector in pure Python."""
        signature = 0
        for i, plane in enumerate(planes):
            if sum(v * p for v, p in zip(vec, plane)) >= 0.0:
                signature |= 1 << i
        return signature

    def _hash_all_np(self, mat_normed: Any) -> list[list[int]]:
        """Compute signatures for (N, D) matrix across (T, P, D) hyperplanes."""
        n = int(mat_normed.shape[0])
        t_cnt = self._num_tables
        p_cnt = self._num_planes
        planes_2d = self._planes_np.reshape(t_cnt * p_cnt, self._dim)
        proj = mat_normed @ planes_2d.T  # (N, T * P)
        bits = (proj >= 0.0).reshape(n, t_cnt, p_cnt)
        if self._bit_weights is not None:
            sigs = (bits * self._bit_weights).sum(axis=2)  # (N, T) int64
            return [sigs[:, t].tolist() for t in range(t_cnt)]

        # Arbitrary-precision fallback for > 62 planes
        out: list[list[int]] = []
        bits_list = bits.tolist()
        for t in range(t_cnt):
            col: list[int] = []
            for row_bits in bits_list:
                sig = 0
                for b_idx, flag in enumerate(row_bits[t]):
                    if flag:
                        sig |= 1 << b_idx
                col.append(sig)
            out.append(col)
        return out

    def _hash_query_np(self, q_normed: Any) -> list[int]:
        """Compute signatures for a single query vector across all tables."""
        t_cnt = self._num_tables
        p_cnt = self._num_planes
        planes_2d = self._planes_np.reshape(t_cnt * p_cnt, self._dim)
        proj = (planes_2d @ q_normed).reshape(t_cnt, p_cnt)
        bits = proj >= 0.0
        if self._bit_weights is not None:
            sigs = (bits * self._bit_weights).sum(axis=1)
            return sigs.tolist()
        out: list[int] = []
        for row_bits in bits.tolist():
            sig = 0
            for b_idx, flag in enumerate(row_bits):
                if flag:
                    sig |= 1 << b_idx
            out.append(sig)
        return out

    def build(self, vectors: list[list[float]], ids: list[str]) -> None:
        """Build LSH hash tables from vectors."""
        self._validate_inputs(vectors, ids)
        self._ids = list(ids)
        self._id_to_row = {cid: i for i, cid in enumerate(self._ids)}
        self._tables = []
        self._normed = None
        self._planes_np = None
        self._bit_weights = None
        self._vectors_py = []
        self._planes_py = []

        if not vectors:
            self._dim = 0
            self._count = 0
            return

        dim = len(vectors[0])
        self._dim = dim
        self._count = len(vectors)

        if HAS_NUMPY:
            mat = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            safe = np.where(norms == 0.0, 1.0, norms)
            normed = np.where(norms == 0.0, 0.0, mat / safe).astype(
                np.float32, copy=False
            )
            self._normed = normed

            rng_np = np.random.default_rng(self._seed)
            planes = rng_np.standard_normal(
                (self._num_tables, self._num_planes, dim)
            ).astype(np.float32)
            p_norms = np.linalg.norm(planes, axis=2, keepdims=True)
            p_safe = np.where(p_norms == 0.0, 1.0, p_norms)
            self._planes_np = (planes / p_safe).astype(np.float32, copy=False)

            if self._num_planes <= 62:
                self._bit_weights = (
                    1 << np.arange(self._num_planes, dtype=np.int64)
                )

            cols = self._hash_all_np(normed)
            tables: list[dict[int, list[int]]] = [
                {} for _ in range(self._num_tables)
            ]
            for t_idx, col in enumerate(cols):
                table = tables[t_idx]
                for row_idx, sig in enumerate(col):
                    bucket = table.get(sig)
                    if bucket is None:
                        table[sig] = [row_idx]
                    else:
                        bucket.append(row_idx)
            self._tables = tables
            return

        # Pure-Python fallback
        rng = random.Random(self._seed)
        self._vectors_py = [list(v) for v in vectors]
        self._planes_py = []
        for _ in range(self._num_tables):
            table_planes: list[list[float]] = []
            for _ in range(self._num_planes):
                plane = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                plane_norm = math.sqrt(sum(x * x for x in plane))
                if plane_norm > 0.0:
                    plane = [x / plane_norm for x in plane]
                table_planes.append(plane)
            self._planes_py.append(table_planes)

        tables_py: list[dict[int, list[int]]] = [{} for _ in range(self._num_tables)]
        for row_idx, vec in enumerate(self._vectors_py):
            for t_idx, planes_t in enumerate(self._planes_py):
                sig = self._hash_py(vec, planes_t)
                bucket = tables_py[t_idx].get(sig)
                if bucket is None:
                    tables_py[t_idx][sig] = [row_idx]
                else:
                    bucket.append(row_idx)
        self._tables = tables_py

    def _collect_candidates(self, signatures: list[int], k: int) -> set[int]:
        """Collect candidate row indices across exact + 1-bit + 2-bit probes."""
        candidates: set[int] = set()
        probe_limit = min(self._max_probe_bits, self._num_planes)
        min_candidates = max(k * 8, 64)

        # Pass 1: exact bucket + 1-bit flip probes across all tables
        for t_idx, signature in enumerate(signatures):
            table = self._tables[t_idx]
            bucket = table.get(signature)
            if bucket:
                candidates.update(bucket)

            for bit_pos in range(probe_limit):
                bucket = table.get(signature ^ (1 << bit_pos))
                if bucket:
                    candidates.update(bucket)

        # Pass 2: 2-bit flips until we reach min_candidates
        if len(candidates) < min_candidates and probe_limit >= 2:
            for t_idx, signature in enumerate(signatures):
                table = self._tables[t_idx]
                for b1 in range(probe_limit):
                    sig_b1 = signature ^ (1 << b1)
                    for b2 in range(b1 + 1, probe_limit):
                        bucket = table.get(sig_b1 ^ (1 << b2))
                        if bucket:
                            candidates.update(bucket)
                    if len(candidates) >= min_candidates:
                        break
                if len(candidates) >= min_candidates:
                    break

        return candidates

    def query(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        """Query for k nearest neighbors using exact + multi-probe bucket lookup."""
        return self.query_subset(vector, k, allowed_ids=None)

    def query_subset(
        self,
        vector: list[float],
        k: int,
        allowed_ids: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        """Query for k nearest neighbors optionally restricted to allowed_ids."""
        self.last_candidates_scanned = 0
        if k <= 0 or not self._tables or self._count == 0:
            return []

        if self._dim and len(vector) != self._dim:
            raise ValueError("Query vector dimensionality mismatch")

        if allowed_ids is not None and not allowed_ids:
            return []

        if HAS_NUMPY and self._normed is not None:
            q_raw = np.asarray(vector, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_raw))
            q_normed = (
                (q_raw / np.float32(q_norm))
                if q_norm > 0.0
                else np.zeros(self._dim, dtype=np.float32)
            )
            signatures = self._hash_query_np(q_normed)
            candidates = self._collect_candidates(signatures, k)
            if allowed_ids is not None:
                allowed_rows = {
                    self._id_to_row[cid] for cid in allowed_ids if cid in self._id_to_row
                }
                candidates = candidates.intersection(allowed_rows)
            if not candidates:
                return []

            cand_arr = np.fromiter(candidates, dtype=np.int32, count=len(candidates))
            self.last_candidates_scanned = int(cand_arr.size)
            if q_norm == 0.0:
                scores = np.zeros(cand_arr.size, dtype=np.float32)
            else:
                scores = self._normed[cand_arr] @ q_normed

            top_n = min(k, int(scores.size))
            if top_n < int(scores.size):
                part = np.argpartition(-scores, top_n - 1)[:top_n]
                order = part[np.argsort(-scores[part])]
            else:
                order = np.argsort(-scores)
            return [
                (self._ids[int(cand_arr[pos])], float(scores[pos])) for pos in order
            ]

        # Pure-Python fallback
        signatures = [self._hash_py(vector, planes) for planes in self._planes_py]
        candidates = self._collect_candidates(signatures, k)
        if allowed_ids is not None:
            allowed_rows = {
                self._id_to_row[cid] for cid in allowed_ids if cid in self._id_to_row
            }
            candidates = candidates.intersection(allowed_rows)
        if not candidates:
            return []

        self.last_candidates_scanned = len(candidates)
        scored = [
            (self._ids[r], cosine_similarity(vector, self._vectors_py[r]))
            for r in candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def size(self) -> int:
        return self._count

    def estimated_bytes(self) -> int:
        if self._count == 0:
            return 128
        if HAS_NUMPY and self._normed is not None:
            vec_bytes = int(self._normed.nbytes)
            planes_bytes = (
                int(self._planes_np.nbytes) if self._planes_np is not None else 0
            )
            bucket_bytes = sum(len(tbl) * 64 for tbl in self._tables)
            entries_bytes = self._num_tables * self._count * 8 + bucket_bytes
            return 128 + vec_bytes + planes_bytes + entries_bytes + self._count * 48

        planes_bytes = self._num_tables * self._num_planes * (self._dim * 8 + 64)
        vec_bytes = self._count * (self._dim * 28 + 64)
        entries_bytes = self._num_tables * self._count * 8 + self._count * 48
        return 128 + vec_bytes + planes_bytes + entries_bytes

    def metric(self) -> str:
        return DistanceMetric.COSINE.value

    def kind(self) -> str:
        return IndexAlgorithm.LSH.value
