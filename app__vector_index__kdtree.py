"""KD-Tree index implementation for Euclidean distance."""

from __future__ import annotations

from heapq import heappop, heappush
from typing import Optional

from app.core.constants import DistanceMetric, IndexAlgorithm
from app.vector_index.base import VectorIndex, euclidean_distance


class KDNode:
    """Node in a KD-Tree."""

    __slots__ = ("point", "point_id", "axis", "left", "right")

    def __init__(
        self,
        point: list[float],
        point_id: str,
        axis: int,
        left: Optional["KDNode"],
        right: Optional["KDNode"],
    ) -> None:
        self.point = point
        self.point_id = point_id
        self.axis = axis
        self.left = left
        self.right = right


def build_kd(
    points: list[list[float]], ids: list[str], depth: int = 0
) -> Optional[KDNode]:
    """Recursively build a balanced KD-Tree."""
    if not points:
        return None

    k = len(points[0])
    axis = depth % k

    combined = list(zip(points, ids))
    combined.sort(key=lambda x: x[0][axis])
    median = len(combined) // 2

    median_point, median_id = combined[median]

    left_points = [p for p, _ in combined[:median]]
    left_ids = [i for _, i in combined[:median]]
    left = build_kd(left_points, left_ids, depth + 1)

    right_points = [p for p, _ in combined[median + 1 :]]
    right_ids = [i for _, i in combined[median + 1 :]]
    right = build_kd(right_points, right_ids, depth + 1)

    return KDNode(median_point, median_id, axis, left, right)


def kd_query(
    node: Optional[KDNode],
    target: list[float],
    k: int,
    heap: list[tuple[float, str]],
    counter: list[int],
) -> None:
    """Query a KD-Tree for k nearest neighbors with branch pruning."""
    if node is None:
        return

    counter[0] += 1
    dist = euclidean_distance(target, node.point)

    heappush(heap, (-dist, node.point_id))
    if len(heap) > k:
        heappop(heap)

    axis = node.axis
    diff = target[axis] - node.point[axis]

    if diff < 0:
        first, second = node.left, node.right
    else:
        first, second = node.right, node.left

    kd_query(first, target, k, heap, counter)

    if len(heap) < k or abs(diff) < -heap[0][0]:
        kd_query(second, target, k, heap, counter)


class KDTreeIndex(VectorIndex):
    """KD-Tree index for Euclidean distance search."""

    def __init__(self) -> None:
        self._root: Optional[KDNode] = None
        self._dim: int = 0
        self._count: int = 0
        self.last_candidates_scanned = 0

    def build(self, vectors: list[list[float]], ids: list[str]) -> None:
        """Build the KD-Tree from vectors."""
        self._validate_inputs(vectors, ids)

        if not vectors:
            self._root = None
            self._dim = 0
            self._count = 0
            return

        self._dim = len(vectors[0])
        self._count = len(vectors)
        self._root = build_kd(vectors, ids)

    def query(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        """Query for k nearest neighbors."""
        self.last_candidates_scanned = 0
        if k <= 0 or self._root is None:
            return []

        if self._dim and len(vector) != self._dim:
            raise ValueError("Query vector dimensionality mismatch")

        heap: list[tuple[float, str]] = []
        counter = [0]
        kd_query(self._root, vector, k, heap, counter)
        self.last_candidates_scanned = counter[0]

        heap.sort(reverse=True)
        return [(pid, 1.0 / (1.0 + (-d))) for d, pid in heap]

    def size(self) -> int:
        return self._count

    def estimated_bytes(self) -> int:
        # __slots__ KDNode (~72 B) + references/IDs (~96 B) per node
        return 64 + self._count * 168

    def metric(self) -> str:
        return DistanceMetric.EUCLIDEAN.value

    def kind(self) -> str:
        return IndexAlgorithm.KDTREE.value
