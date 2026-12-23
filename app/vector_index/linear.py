"""Linear search index implementation."""

from app.core.constants import DistanceMetric, IndexAlgorithm
from app.vector_index.base import VectorIndex, cosine_similarity, euclidean_distance


class LinearIndex(VectorIndex):
    """Linear search index supporting cosine and euclidean metrics."""

    def __init__(self, metric: str = "cosine") -> None:
        self._metric = DistanceMetric(metric).value
        self._vectors: list[list[float]] = []
        self._ids: list[str] = []
        self._dim: int = 0
        self.last_candidates_scanned = 0

    def build(self, vectors: list[list[float]], ids: list[str]) -> None:
        self._validate_inputs(vectors, ids)
        self._vectors = vectors
        self._ids = ids
        self._dim = len(vectors[0]) if vectors else 0

    def query(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        self.last_candidates_scanned = 0
        if not self._vectors or k <= 0:
            return []

        self._validate_query_dim(vector, self._vectors)
        self.last_candidates_scanned = len(self._vectors)
        scores: list[tuple[str, float]] = []
        if self._metric == DistanceMetric.COSINE.value:
            for cid, vec in zip(self._ids, self._vectors):
                scores.append((cid, cosine_similarity(vector, vec)))
        else:
            for cid, vec in zip(self._ids, self._vectors):
                dist = euclidean_distance(vector, vec)
                scores.append((cid, 1.0 / (1.0 + dist)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def size(self) -> int:
        return len(self._ids)

    def estimated_bytes(self) -> int:
        # Reference list + ID strings + pointer overhead (vectors live in repo)
        return 64 + len(self._ids) * 96

    def metric(self) -> str:
        return self._metric

    def kind(self) -> str:
        return IndexAlgorithm.LINEAR.value
