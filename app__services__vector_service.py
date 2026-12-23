import logging
import os
from typing import Optional

from app.repositories import InMemoryRepository
from app.repositories.base import VectorRepository
from app.services.autotuner_service import AutoTunerService
from app.services.benchmark_service import BenchmarkService
from app.services.chunk_service import ChunkService
from app.services.cluster_service import ClusterService
from app.services.document_service import DocumentService
from app.services.index_service import IndexService
from app.services.library_service import LibraryService
from app.services.memory_manager import MemoryManager
from app.services.snapshot_service import SnapshotService
from app.services.version_manager import VersionManager


class VectorDBService:
    def __init__(
        self,
        repo: Optional[VectorRepository] = None,
        *,
        autoload: Optional[bool] = None,
    ) -> None:
        self.repository = repo or InMemoryRepository()
        self.logger = logging.getLogger(self.__class__.__name__)

        # Core services
        self.indices = IndexService(self.repository)
        self.memory = MemoryManager(self.repository)
        self.memory.bind_index_hooks(
            evict_index_cb=self.indices.evict_index,
            get_index_bytes_cb=self.indices.get_index_bytes_map,
            get_cache_bytes_cb=self.indices.get_query_cache_bytes,
            clear_query_cache_cb=self.indices.clear_query_cache,
        )

        self.libraries = LibraryService(
            self.repository, self.indices, self.memory
        )
        self.documents = DocumentService(self.repository, self.indices)
        self.chunks = ChunkService(self.repository, self.indices, self.memory)
        self.snapshots = SnapshotService(self.repository, self.indices)

        # MemCloud PS-10 services
        self.versions = VersionManager(
            self.repository, self.indices, memory_manager=self.memory
        )
        if isinstance(self.repository, InMemoryRepository):
            self.cluster = ClusterService(self.repository, self.indices)
        else:
            fallback_repo = InMemoryRepository()
            self.cluster = ClusterService(fallback_repo, self.indices)
        self.versions.bind_commit_callback(self.cluster.on_primary_commit)
        self.benchmarks = BenchmarkService()
        self.autotuner = AutoTunerService(self.repository, self.indices)

        should_autoload = (
            autoload
            if autoload is not None
            else os.getenv("MEMCLOUD_AUTOLOAD_VERSION", "true").lower()
            in ("1", "true", "yes", "on")
        )
        if should_autoload:
            self.versions.autoload_latest()
