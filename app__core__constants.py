"""Application constants."""

from __future__ import annotations

from enum import Enum

# Search constants
DEFAULT_SEARCH_MULTIPLIER = 3
MAX_SEARCH_BUFFER = 50
MIN_SEARCH_K = 1


# Index algorithms
class IndexAlgorithm(str, Enum):
    """Enumeration of available index algorithms."""

    LINEAR = "linear"
    VECTORIZED = "vectorized"
    QUANTIZED_INT8 = "quantized_int8"
    BINARY_HAMMING = "binary_hamming"
    KDTREE = "kdtree"
    LSH = "lsh"
    HNSW = "hnsw"


# Distance metrics
class DistanceMetric(str, Enum):
    """Enumeration of available distance metrics."""

    COSINE = "cosine"
    EUCLIDEAN = "euclidean"


# Algorithm-metric compatibility
ALGORITHM_METRICS = {
    IndexAlgorithm.LINEAR: [DistanceMetric.COSINE, DistanceMetric.EUCLIDEAN],
    IndexAlgorithm.VECTORIZED: [DistanceMetric.COSINE, DistanceMetric.EUCLIDEAN],
    IndexAlgorithm.QUANTIZED_INT8: [DistanceMetric.COSINE],
    IndexAlgorithm.BINARY_HAMMING: [DistanceMetric.COSINE],
    IndexAlgorithm.KDTREE: [DistanceMetric.EUCLIDEAN],
    IndexAlgorithm.LSH: [DistanceMetric.COSINE],
    IndexAlgorithm.HNSW: [DistanceMetric.COSINE, DistanceMetric.EUCLIDEAN],
}

# HTTP configuration
HTTP_TIMEOUT = 30.0
HTTP_POOL_SIZE = 10
HTTP_KEEPALIVE_CONNECTIONS = 5
HTTP_KEEPALIVE_EXPIRY = 30.0

# Embedding API configuration
EMBEDDING_MAX_RETRIES = 3
EMBEDDING_RETRY_DELAY = 1.0
EMBEDDING_RETRY_BACKOFF = 2.0

# Validation limits
MAX_TEXT_LENGTH = 10000
MIN_TEXT_LENGTH = 1
