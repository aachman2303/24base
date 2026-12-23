"""Custom exceptions for the MemCloud vector database application."""

from __future__ import annotations

from typing import Any, Optional


class VectorDBException(Exception):
    """Base exception for vector database operations."""

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ResourceNotFoundException(VectorDBException):
    """Raised when a requested resource is not found."""

    def __init__(self, resource_type: str, resource_id: str) -> None:
        message = f"{resource_type} not found: {resource_id}"
        super().__init__(
            message, {"resource_type": resource_type, "resource_id": resource_id}
        )
        self.resource_type = resource_type
        self.resource_id = resource_id


class DimensionalityMismatchException(VectorDBException):
    """Raised when vector dimensions don't match."""

    def __init__(self, expected: int, got: int) -> None:
        message = f"Embedding dimensionality mismatch: expected {expected}, got {got}"
        super().__init__(message, {"expected": expected, "got": got})
        self.expected = expected
        self.got = got


class IndexNotBuiltException(VectorDBException):
    """Raised when trying to search without a built index."""


class InvalidMetricException(VectorDBException):
    """Raised when an invalid metric is specified for an index type."""

    def __init__(self, algorithm: str, metric: str, supported: list[str]) -> None:
        message = (
            f"{algorithm} does not support metric '{metric}'. "
            f"Supported: {', '.join(supported)}"
        )
        super().__init__(
            message, {"algorithm": algorithm, "metric": metric, "supported": supported}
        )


class InvalidAlgorithmException(VectorDBException):
    """Raised when an unknown indexing algorithm is specified."""

    def __init__(self, algorithm: str, available: list[str]) -> None:
        message = (
            f"Unknown index algorithm '{algorithm}'. Available: {', '.join(available)}"
        )
        super().__init__(message, {"algorithm": algorithm, "available": available})


class MemoryLimitExceededException(VectorDBException):
    """Raised when a write exceeds the configured memory budget under 'none' eviction."""

    def __init__(self, required_bytes: int, used_bytes: int, limit_bytes: int) -> None:
        message = (
            f"Memory limit exceeded: need {required_bytes} B, "
            f"used {used_bytes} B / limit {limit_bytes} B"
        )
        super().__init__(
            message,
            {
                "required_bytes": required_bytes,
                "used_bytes": used_bytes,
                "limit_bytes": limit_bytes,
            },
        )


class ChecksumMismatchException(VectorDBException):
    """Raised when a snapshot or version file fails SHA-256 verification."""

    def __init__(self, expected: str, actual: str, target: str) -> None:
        message = (
            f"Checksum mismatch for {target}: expected {expected[:12]}..., "
            f"got {actual[:12]}..."
        )
        super().__init__(
            message, {"expected": expected, "actual": actual, "target": target}
        )


class ReplicaUnavailableException(VectorDBException):
    """Raised when no replica or primary node can satisfy a read request."""


class InvalidSnapshotIdException(VectorDBException):
    """Raised when a snapshot ID fails safety validation (e.g. path traversal)."""

    def __init__(self, snapshot_id: str) -> None:
        super().__init__(
            f"Invalid snapshot identifier: {snapshot_id!r}",
            {"snapshot_id": snapshot_id},
        )
