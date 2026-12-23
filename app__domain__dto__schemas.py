from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator
from pydantic.config import ConfigDict

from app.core.constants import MAX_TEXT_LENGTH, MIN_TEXT_LENGTH


def _validate_embedding(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("Embedding cannot be empty")
    out: list[float] = []
    for x in values:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError("Embedding must be a list of numbers")
        fx = float(x)
        if not math.isfinite(fx):
            raise ValueError("Embedding values must be finite numbers (no NaN/Inf)")
        out.append(fx)
    return out


def _validate_optional_embedding(
    values: Optional[list[float]],
) -> Optional[list[float]]:
    if values is None:
        return values
    return _validate_embedding(values)


def _validate_non_blank(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} cannot be blank")
    return stripped


def _validate_optional_non_blank(value: Optional[str], field_name: str) -> Optional[str]:
    if value is None:
        return None
    return _validate_non_blank(value, field_name)


def _sanitize_metadata(metadata: dict[str, str]) -> dict[str, str]:
    return {k.strip(): v.strip() for k, v in metadata.items() if k.strip()}


def _sanitize_optional_metadata(
    metadata: Optional[dict[str, str]],
) -> Optional[dict[str, str]]:
    if metadata is None:
        return None
    return _sanitize_metadata(metadata)


class CreateLibraryDTO(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = Field(None, max_length=1000)
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        return _validate_non_blank(v, "name")

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, v: dict[str, str]) -> dict[str, str]:
        return _sanitize_metadata(v)


class UpdateLibraryDTO(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = Field(None, max_length=1000)
    metadata: Optional[dict[str, str]] = Field(None)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_non_blank(v, "name")

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, v: Optional[dict[str, str]]) -> Optional[dict[str, str]]:
        return _sanitize_optional_metadata(v)


class CreateDocumentDTO(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = Field(None, max_length=1000)
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        return _validate_non_blank(v, "title")

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, v: dict[str, str]) -> dict[str, str]:
        return _sanitize_metadata(v)


class UpdateDocumentDTO(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = Field(None, max_length=1000)
    metadata: Optional[dict[str, str]] = Field(None)

    @field_validator("title")
    @classmethod
    def validate_title(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_non_blank(v, "title")

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, v: Optional[dict[str, str]]) -> Optional[dict[str, str]]:
        return _sanitize_optional_metadata(v)


class CreateChunkDTO(BaseModel):
    document_id: str = Field(...)
    text: str = Field(..., min_length=MIN_TEXT_LENGTH, max_length=MAX_TEXT_LENGTH)
    embedding: list[float] = Field(
        ..., min_length=1, description="Non-empty embedding vector"
    )
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        return _validate_non_blank(v, "text")

    @field_validator("embedding")
    @classmethod
    def validate_embedding(cls, v: list[float]) -> list[float]:
        return _validate_embedding(v)

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, v: dict[str, str]) -> dict[str, str]:
        return _sanitize_metadata(v)

    model_config = ConfigDict(extra="ignore")


class UpdateChunkDTO(BaseModel):
    text: Optional[str] = Field(
        None, min_length=MIN_TEXT_LENGTH, max_length=MAX_TEXT_LENGTH
    )
    embedding: Optional[list[float]] = Field(None, min_length=1)
    metadata: Optional[dict[str, str]] = Field(None)

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: Optional[str]) -> Optional[str]:
        return _validate_optional_non_blank(v, "text")

    @field_validator("embedding")
    @classmethod
    def validate_embedding(cls, v: Optional[list[float]]) -> Optional[list[float]]:
        return _validate_optional_embedding(v)

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, v: Optional[dict[str, str]]) -> Optional[dict[str, str]]:
        return _sanitize_optional_metadata(v)

    model_config = ConfigDict(extra="ignore")


class IndexBuildRequestDTO(BaseModel):
    algorithm: str = Field(...)
    metric: str = Field(...)

    @field_validator("algorithm", "metric")
    @classmethod
    def validate_lowercase(cls, v: str) -> str:
        return v.lower().strip()


class FilterPredicateDTO(BaseModel):
    field: str = Field(..., min_length=1, max_length=120)
    op: Literal["eq", "ne", "in", "prefix", "contains", "gt", "gte", "lt", "lte"] = "eq"
    value: Any = Field(...)


class SearchRequestDTO(BaseModel):
    vector: list[float] = Field(..., min_length=1, description="Non-empty query vector")
    k: int = Field(..., ge=1, le=100)
    metadata_filters: dict[str, str] = Field(default_factory=dict)
    where: list[FilterPredicateDTO] = Field(default_factory=list)
    filter_mode: Literal["auto", "pre", "post"] = "auto"
    use_cache: bool = True
    routing: Literal["round_robin", "least_loaded", "primary_only", "version_pinned"] = (
        "round_robin"
    )
    min_version: Optional[int] = Field(None, ge=0)

    @field_validator("vector")
    @classmethod
    def validate_vector(cls, v: list[float]) -> list[float]:
        return _validate_embedding(v)

    @field_validator("metadata_filters")
    @classmethod
    def validate_filters(cls, v: dict[str, str]) -> dict[str, str]:
        return _sanitize_metadata(v)


class LibraryDTO(BaseModel):
    id: str
    name: str
    description: Optional[str]
    metadata: dict[str, str]
    embedding_dim: Optional[int] = None


class DocumentDTO(BaseModel):
    id: str
    library_id: str
    title: str
    description: Optional[str]
    metadata: dict[str, str]


class ChunkDTO(BaseModel):
    id: str
    document_id: str
    text: str
    embedding: list[float]
    metadata: dict[str, str]


class IndexInfoDTO(BaseModel):
    library_id: str
    algorithm: str
    metric: str
    dirty: bool = False
    chunk_count: int = 0
    version: int = 0
    last_built_at: Optional[str] = None
    estimated_bytes: int = 0
    inverted_fields: list[str] = Field(default_factory=list)
    posting_lists_count: int = 0


class QueryPlanDTO(BaseModel):
    algorithm: str
    metric: str
    backend: str = "pure-python"
    filter_mode: str = "none"
    candidates_scanned: int = 0
    posting_lists_touched: int = 0
    filter_matched_count: Optional[int] = None
    execution_time_ms: float = 0.0
    cache_hit: bool = False
    index_rebuilt: bool = False
    served_by_node: str = "primary"
    data_version: int = 0
    fallback_used: bool = False


class SearchResultItemDTO(BaseModel):
    chunk_id: str
    document_id: str
    score: float
    text: str
    metadata: dict[str, str]


class SearchResponseDTO(BaseModel):
    results: list[SearchResultItemDTO]
    metric: Optional[str]
    algorithm: Optional[str]
    query_plan: Optional[QueryPlanDTO] = None


class AutoTuneRequestDTO(BaseModel):
    memory_limit_kb: float = Field(default=512.0, gt=0)
    min_recall_pct: float = Field(default=95.0, ge=0.0, le=100.0)
    metric: Literal["cosine", "euclidean"] = "cosine"
    num_vectors: int = Field(default=500, ge=50, le=20000)
    dim: int = Field(default=32, ge=4, le=256)
    num_queries: int = Field(default=30, ge=5, le=200)
    k: int = Field(default=10, ge=1, le=50)
    seed: int = 42
    library_id: Optional[str] = None
    apply_to_library: bool = False


class AutoTuneCandidateDTO(BaseModel):
    algorithm: str
    engine: str
    metric: str
    backend: str
    build_time_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    throughput_qps: float
    memory_kb: float
    recall_at_k_pct: float
    meets_memory: bool
    meets_recall: bool
    qualifies: bool
    rejection_reason: Optional[str] = None


class AutoTuneResponseDTO(BaseModel):
    qualified: bool
    selected: Optional[AutoTuneCandidateDTO] = None
    closest_fallback: Optional[AutoTuneCandidateDTO] = None
    applied_to_library: bool
    applied_library_id: Optional[str] = None
    message: str
    constraints: dict[str, Any]
    candidates: list[AutoTuneCandidateDTO]
