"""HNSW (Hierarchical Navigable Small World) vector index implementation.

Uses `hnswlib` C++ bindings when a compatible prebuilt wheel is available
(`HAS_HNSWLIB = True`), and falls back transparently to a built-in
multi-layer navigable small-world proximity graph in NumPy/Python when
`hnswlib` is unavailable.
"""

from __future__ import annotations

import heapq
import math
import random
from typing import Any, Optional

from app.core.constants import DistanceMetric, IndexAlgorithm
from app.vector_index.base import VectorIndex

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - stdlib fallback
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import hnswlib  # type: ignore[import-not-found]

    HAS_HNSWLIB = True
except ImportError:
    hnswlib = None  # type: ignore[assignment]
    HAS_HNSWLIB = False


class HNSWIndex(VectorIndex):
    """Hierarchical Navigable Small World (HNSW) approximate nearest neighbor index."""

    def __init__(
        self,
        metric: str = "cosine",
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        seed: int = 42,
    ) -> None:
        self._metric = DistanceMetric(metric).value
        self._m = max(2, int(m))
        self._ef_construction = max(self._m, int(ef_construction))
        self._ef_search = max(1, int(ef_search))
        self._seed = int(seed)

        self._ids: list[str] = []
        self._id_to_row: dict[str, int] = {}
        self._dim: int = 0
        self._count: int = 0
        self._zero_rows: set[int] = set()

        # Primary hnswlib state
        self._hnsw_index: Any = None

        # Contiguous float32 storage (normalized for cosine, raw for euclidean)
        self._data: Any = None  # np.ndarray (N, D) float32 when HAS_NUMPY
        self._py_vecs: list[list[float]] = []

        # Built-in HNSW multi-layer proximity graph state
        self._layer0: list[list[int]] = []
        self._upper_layers: list[dict[int, list[int]]] = []
        self._entry_point: int = -1
        self._max_level: int = -1

        self.last_candidates_scanned = 0
        if HAS_HNSWLIB:
            self.backend = "hnswlib-cpp"
        elif HAS_NUMPY:
            self.backend = "numpy-hnsw-graph"
        else:
            self.backend = "python-hnsw-graph"

    def build(self, vectors: list[list[float]], ids: list[str]) -> None:
        """Build the HNSW index from vectors and IDs."""
        self._validate_inputs(vectors, ids)
        self._ids = list(ids)
        self._id_to_row = {cid: i for i, cid in enumerate(self._ids)}
        self._zero_rows = set()
        self._hnsw_index = None
        self._data = None
        self._py_vecs = []
        self._layer0 = []
        self._upper_layers = []
        self._entry_point = -1
        self._max_level = -1

        if not vectors:
            self._dim = 0
            self._count = 0
            return

        n = len(vectors)
        dim = len(vectors[0])
        self._dim = dim
        self._count = n
        is_cosine = self._metric == DistanceMetric.COSINE.value

        if HAS_NUMPY:
            mat = np.asarray(vectors, dtype=np.float32)
            if is_cosine:
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                zero_mask = norms[:, 0] == 0.0
                if bool(np.any(zero_mask)):
                    self._zero_rows = set(np.flatnonzero(zero_mask).tolist())
                safe = np.where(norms == 0.0, 1.0, norms)
                self._data = np.where(norms == 0.0, 0.0, mat / safe).astype(
                    np.float32, copy=False
                )
            else:
                self._data = np.ascontiguousarray(mat, dtype=np.float32)

        if HAS_HNSWLIB:
            space = "cosine" if is_cosine else "l2"
            idx = hnswlib.Index(space=space, dim=dim)
            idx.init_index(
                max_elements=n,
                ef_construction=self._ef_construction,
                M=self._m,
                random_seed=self._seed,
            )
            idx.set_num_threads(1)
            idx.add_items(
                self._data if HAS_NUMPY else vectors,
                np.arange(n, dtype=np.int64) if HAS_NUMPY else list(range(n)),
            )
            idx.set_ef(self._ef_search)
            self._hnsw_index = idx
            return

        if not HAS_NUMPY:
            py_vecs: list[list[float]] = []
            for row_idx, vec in enumerate(vectors):
                if is_cosine:
                    v_norm = math.sqrt(sum(x * x for x in vec))
                    if v_norm == 0.0:
                        self._zero_rows.add(row_idx)
                        py_vecs.append([0.0] * dim)
                    else:
                        py_vecs.append([x / v_norm for x in vec])
                else:
                    py_vecs.append([float(x) for x in vec])
            self._py_vecs = py_vecs

        self._build_graph(n, is_cosine)

    def _dist_one(self, idx_a: int, qv: Any, is_cosine: bool) -> float:
        if HAS_NUMPY and self._data is not None:
            if is_cosine:
                return float(1.0 - np.dot(self._data[idx_a], qv))
            diff = self._data[idx_a] - qv
            return float(np.dot(diff, diff))
        va = self._py_vecs[idx_a]
        if is_cosine:
            return 1.0 - sum(x * y for x, y in zip(va, qv))
        return sum((x - y) * (x - y) for x, y in zip(va, qv))

    def _dist_batch(self, idxs: list[int], qv: Any, is_cosine: bool) -> list[float]:
        if HAS_NUMPY and self._data is not None:
            sub = self._data[idxs]
            if is_cosine:
                return (1.0 - (sub @ qv)).tolist()
            diff = sub - qv
            return np.einsum("ij,ij->i", diff, diff).tolist()
        if is_cosine:
            return [
                1.0 - sum(x * y for x, y in zip(self._py_vecs[i], qv)) for i in idxs
            ]
        return [
            sum((x - y) * (x - y) for x, y in zip(self._py_vecs[i], qv)) for i in idxs
        ]

    def _build_graph(self, n: int, is_cosine: bool) -> None:
        rng = random.Random(self._seed)
        m = self._m
        m_max = m
        m_max0 = m * 2
        m_l = 1.0 / math.log(m)
        ef_c = self._ef_construction
        batch_pop = 8 if HAS_NUMPY else 1

        layer0: list[list[int]] = [[] for _ in range(n)]
        layer0_dists: list[list[float]] = [[] for _ in range(n)]
        upper_layers: list[dict[int, list[int]]] = []
        upper_dists: list[dict[int, list[float]]] = []

        visited_mark = [0] * n
        stamp = 0
        heappush = heapq.heappush
        heappop = heapq.heappop

        l0 = int(-math.log(max(rng.random(), 1e-12)) * m_l)
        while len(upper_layers) < l0:
            upper_layers.append({})
            upper_dists.append({})
        for lv in range(l0):
            upper_layers[lv][0] = []
            upper_dists[lv][0] = []

        entry = 0
        max_lvl = l0

        for i in range(1, n):
            lvl = int(-math.log(max(rng.random(), 1e-12)) * m_l)
            while len(upper_layers) < lvl:
                upper_layers.append({})
                upper_dists.append({})
            for lv in range(lvl):
                upper_layers[lv][i] = []
                upper_dists[lv][i] = []

            qv = self._data[i] if (HAS_NUMPY and self._data is not None) else self._py_vecs[i]
            curr = entry
            curr_d = self._dist_one(curr, qv, is_cosine)

            # Greedy descent on upper layers above node i's top level
            for lv in range(max_lvl, lvl, -1):
                glv = upper_layers[lv - 1]
                changed = True
                while changed:
                    changed = False
                    nbrs = glv[curr]
                    if nbrs:
                        dists = self._dist_batch(nbrs, qv, is_cosine)
                        for nb, nd in zip(nbrs, dists):
                            if nd < curr_d:
                                curr_d = nd
                                curr = nb
                                changed = True

            # Search & connect on layers min(lvl, max_lvl) .. 0
            top_connect = min(lvl, max_lvl)
            for lv in range(top_connect, -1, -1):
                glv_any: Any = layer0 if lv == 0 else upper_layers[lv - 1]
                dlv_any: Any = layer0_dists if lv == 0 else upper_dists[lv - 1]

                stamp += 1
                s = stamp
                visited_mark[curr] = s
                d0 = self._dist_one(curr, qv, is_cosine)
                cand: list[tuple[float, int]] = [(d0, curr)]
                res: list[tuple[float, int]] = [(-d0, curr)]

                while cand:
                    if batch_pop > 1 and len(cand) > 1:
                        batch_nodes: list[int] = []
                        worst_d = -res[0][0]
                        full = len(res) >= ef_c
                        for _ in range(batch_pop):
                            if not cand:
                                break
                            cd, cn = heappop(cand)
                            if full and cd > worst_d:
                                cand.clear()
                                break
                            batch_nodes.append(cn)
                        if not batch_nodes:
                            break
                        unv: list[int] = []
                        for cn in batch_nodes:
                            for nb in glv_any[cn]:
                                if visited_mark[nb] != s:
                                    visited_mark[nb] = s
                                    unv.append(nb)
                    else:
                        cd, cn = heappop(cand)
                        if len(res) >= ef_c and cd > -res[0][0]:
                            break
                        unv = []
                        for nb in glv_any[cn]:
                            if visited_mark[nb] != s:
                                visited_mark[nb] = s
                                unv.append(nb)

                    if unv:
                        dists = self._dist_batch(unv, qv, is_cosine)
                        for nb, nd in zip(unv, dists):
                            if len(res) < ef_c or nd < -res[0][0]:
                                heappush(cand, (nd, nb))
                                heappush(res, (-nd, nb))
                                if len(res) > ef_c:
                                    heappop(res)

                ordered = sorted((-d, idx) for d, idx in res)
                m_cap = m_max0 if lv == 0 else m_max
                selected = ordered[:m_cap]
                glv_any[i] = [idx for _, idx in selected]
                dlv_any[i] = [d for d, _ in selected]

                for d_nb, nb in selected:
                    n_list = glv_any[nb]
                    d_list = dlv_any[nb]
                    n_list.append(i)
                    d_list.append(d_nb)
                    if len(n_list) > m_cap + 8:
                        paired = sorted(zip(d_list, n_list))[:m_cap]
                        dlv_any[nb] = [d for d, _ in paired]
                        glv_any[nb] = [idx for _, idx in paired]

                if ordered:
                    curr = ordered[0][1]

            if lvl > max_lvl:
                max_lvl = lvl
                entry = i

        # Final degree trim to keep adjacency strictly bounded by m_max0 / m_max
        for idx_node in range(n):
            if len(layer0[idx_node]) > m_max0:
                paired = sorted(zip(layer0_dists[idx_node], layer0[idx_node]))[:m_max0]
                layer0[idx_node] = [idx for _, idx in paired]
        for lv_idx, glv_map in enumerate(upper_layers):
            dlv_map = upper_dists[lv_idx]
            for node_id, n_list in glv_map.items():
                if len(n_list) > m_max:
                    paired = sorted(zip(dlv_map[node_id], n_list))[:m_max]
                    glv_map[node_id] = [idx for _, idx in paired]

        self._layer0 = layer0
        self._upper_layers = upper_layers
        self._entry_point = entry
        self._max_level = max_lvl

    def _dist_to_score(self, dist: float, row_idx: int, is_cosine: bool) -> float:
        if is_cosine:
            if row_idx in self._zero_rows:
                return 0.0
            return 1.0 - dist
        return 1.0 / (1.0 + math.sqrt(max(0.0, dist)))

    def query_subset(
        self,
        vector: list[float],
        k: int,
        allowed_ids: Optional[set[str]] = None,
    ) -> list[tuple[str, float]]:
        """Query the HNSW index, or score an exact filtered ID subset."""
        self.last_candidates_scanned = 0
        if k <= 0 or self._count == 0:
            return []
        if len(vector) != self._dim:
            raise ValueError("Query vector dimensionality mismatch")

        is_cosine = self._metric == DistanceMetric.COSINE.value

        if HAS_NUMPY and self._data is not None:
            q_raw = np.asarray(vector, dtype=np.float32)
            if is_cosine:
                q_norm = float(np.linalg.norm(q_raw))
                qv: Any = (q_raw / np.float32(q_norm)) if q_norm > 0.0 else None
            else:
                q_norm = 1.0
                qv = q_raw
        else:
            if is_cosine:
                q_norm = math.sqrt(sum(x * x for x in vector))
                qv = [x / q_norm for x in vector] if q_norm > 0.0 else None
            else:
                q_norm = 1.0
                qv = [float(x) for x in vector]

        if allowed_ids is not None:
            row_idxs = [
                self._id_to_row[cid] for cid in allowed_ids if cid in self._id_to_row
            ]
            if not row_idxs:
                return []
            self.last_candidates_scanned = len(row_idxs)
            if is_cosine and qv is None:
                return [(self._ids[r], 0.0) for r in row_idxs[:k]]

            if HAS_NUMPY and self._data is not None:
                idx_arr = np.asarray(row_idxs, dtype=np.int32)
                if is_cosine:
                    scores = self._data[idx_arr] @ qv
                    if self._zero_rows:
                        for pos, r in enumerate(row_idxs):
                            if r in self._zero_rows:
                                scores[pos] = 0.0
                else:
                    diff = self._data[idx_arr] - qv
                    dists = np.linalg.norm(diff, axis=1)
                    scores = 1.0 / (1.0 + dists)
                top_n = min(k, int(scores.size))
                if top_n < int(scores.size):
                    part = np.argpartition(-scores, top_n - 1)[:top_n]
                    order = part[np.argsort(-scores[part])]
                else:
                    order = np.argsort(-scores)
                return [
                    (self._ids[int(idx_arr[pos])], float(scores[pos])) for pos in order
                ]

            dists = self._dist_batch(row_idxs, qv, is_cosine)
            scored = [
                (self._ids[r], self._dist_to_score(d, r, is_cosine))
                for r, d in zip(row_idxs, dists)
            ]
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:k]

        # Full-index HNSW query
        if is_cosine and qv is None:
            top_n = min(k, self._count)
            self.last_candidates_scanned = top_n
            return [(self._ids[i], 0.0) for i in range(top_n)]

        query_k = min(k, self._count)

        if HAS_HNSWLIB and self._hnsw_index is not None:
            eff_ef = max(self._ef_search, query_k)
            self._hnsw_index.set_ef(eff_ef)
            q_input = qv if (HAS_NUMPY and qv is not None) else vector
            labels, dists_arr = self._hnsw_index.knn_query(q_input, k=query_k)
            self.last_candidates_scanned = min(self._count, eff_ef)
            results: list[tuple[str, float]] = []
            for lbl, d_val in zip(labels[0], dists_arr[0]):
                row = int(lbl)
                results.append(
                    (self._ids[row], self._dist_to_score(float(d_val), row, is_cosine))
                )
            results.sort(key=lambda x: x[1], reverse=True)
            return results[:query_k]

        # Built-in HNSW multi-layer graph search (thread-safe local visited state)
        curr = self._entry_point
        curr_d = self._dist_one(curr, qv, is_cosine)

        for lv in range(self._max_level, 0, -1):
            glv = self._upper_layers[lv - 1]
            changed = True
            while changed:
                changed = False
                nbrs = glv.get(curr)
                if nbrs:
                    dists = self._dist_batch(nbrs, qv, is_cosine)
                    for nb, nd in zip(nbrs, dists):
                        if nd < curr_d:
                            curr_d = nd
                            curr = nb
                            changed = True

        eff_ef = min(self._count, max(self._ef_search, query_k))
        visited = bytearray(self._count)
        visited[curr] = 1
        visited_count = 1
        d0 = self._dist_one(curr, qv, is_cosine)
        cand: list[tuple[float, int]] = [(d0, curr)]
        res: list[tuple[float, int]] = [(-d0, curr)]
        layer0 = self._layer0
        batch_pop = 4 if HAS_NUMPY else 1
        heappush = heapq.heappush
        heappop = heapq.heappop

        while cand:
            if batch_pop > 1 and len(cand) > 1:
                batch_nodes: list[int] = []
                worst_d = -res[0][0]
                full = len(res) >= eff_ef
                for _ in range(batch_pop):
                    if not cand:
                        break
                    cd, cn = heappop(cand)
                    if full and cd > worst_d:
                        cand.clear()
                        break
                    batch_nodes.append(cn)
                if not batch_nodes:
                    break
                unv: list[int] = []
                for cn in batch_nodes:
                    for nb in layer0[cn]:
                        if not visited[nb]:
                            visited[nb] = 1
                            unv.append(nb)
            else:
                cd, cn = heappop(cand)
                if len(res) >= eff_ef and cd > -res[0][0]:
                    break
                unv = []
                for nb in layer0[cn]:
                    if not visited[nb]:
                        visited[nb] = 1
                        unv.append(nb)

            if unv:
                visited_count += len(unv)
                dists = self._dist_batch(unv, qv, is_cosine)
                for nb, nd in zip(unv, dists):
                    if len(res) < eff_ef or nd < -res[0][0]:
                        heappush(cand, (nd, nb))
                        heappush(res, (-nd, nb))
                        if len(res) > eff_ef:
                            heappop(res)

        self.last_candidates_scanned = visited_count
        scored = [
            (self._ids[idx], self._dist_to_score(-neg_d, idx, is_cosine))
            for neg_d, idx in res
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:query_k]

    def query(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        """Query for k nearest neighbors."""
        return self.query_subset(vector, k, allowed_ids=None)

    def size(self) -> int:
        return self._count

    def estimated_bytes(self) -> int:
        if self._count == 0:
            return 128
        if HAS_NUMPY and self._data is not None:
            vec_bytes = int(self._data.nbytes)
        else:
            vec_bytes = self._count * (self._dim * 28 + 64)

        if HAS_HNSWLIB and self._hnsw_index is not None:
            graph_bytes = self._count * (self._m * 2 * 4 + 24)
        else:
            edge_count = sum(len(nbrs) for nbrs in self._layer0)
            upper_nodes = 0
            for glv in self._upper_layers:
                upper_nodes += len(glv)
                edge_count += sum(len(nbrs) for nbrs in glv.values())
            graph_bytes = (self._count + upper_nodes) * 64 + edge_count * 8

        return 128 + vec_bytes + graph_bytes + self._count * 48

    def metric(self) -> str:
        return self._metric

    def kind(self) -> str:
        return IndexAlgorithm.HNSW.value
