from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .constants import DistanceMetric, IndexAlgorithm


@dataclass
class Settings:
    """Application configuration settings for MemCloud."""

    environment: str = field(default_factory=lambda: os.getenv("ENV", "local"))
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", "data")).resolve()
    )
    cohere_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("COHERE_API_KEY")
    )
    default_metric: str = field(
        default_factory=lambda: os.getenv("DEFAULT_METRIC", DistanceMetric.COSINE.value)
    )
    default_index: str = field(
        default_factory=lambda: os.getenv("DEFAULT_INDEX", IndexAlgorithm.LINEAR.value)
    )

    # LSH configuration
    lsh_num_planes: int = field(
        default_factory=lambda: int(os.getenv("LSH_NUM_PLANES", "16"))
    )
    lsh_num_tables: int = field(
        default_factory=lambda: int(os.getenv("LSH_NUM_TABLES", "4"))
    )
    lsh_seed: int = field(default_factory=lambda: int(os.getenv("LSH_SEED", "42")))
    lsh_max_probe_bits: int = field(
        default_factory=lambda: int(os.getenv("LSH_MAX_PROBE_BITS", "8"))
    )

    # MemCloud PS-10: memory management, caching, versioning & replicas
    memory_limit_bytes: int = field(
        default_factory=lambda: int(
            os.getenv("MEMORY_LIMIT_BYTES", str(64 * 1024 * 1024))
        )
    )
    eviction_policy: str = field(
        default_factory=lambda: os.getenv("EVICTION_POLICY", "lru").lower()
    )
    query_cache_size: int = field(
        default_factory=lambda: int(os.getenv("QUERY_CACHE_SIZE", "256"))
    )
    replica_count: int = field(
        default_factory=lambda: int(os.getenv("REPLICA_COUNT", "3"))
    )
    replication_mode: str = field(
        default_factory=lambda: os.getenv("REPLICATION_MODE", "sync").lower()
    )
    replication_lag_ms: int = field(
        default_factory=lambda: int(os.getenv("REPLICATION_LAG_MS", "0"))
    )

    # Logging configuration
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Optional API-key authentication & startup auto-reload
    api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("MEMCLOUD_API_KEY")
    )
    autoload_latest_version: bool = field(
        default_factory=lambda: os.getenv("MEMCLOUD_AUTOLOAD_VERSION", "true").lower()
        in ("1", "true", "yes", "on")
    )

    def __post_init__(self) -> None:
        """Post-initialization to create directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "versions").mkdir(parents=True, exist_ok=True)


settings = Settings()


def configure_logging() -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
