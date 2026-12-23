import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Optional
from uuid import uuid4

from app.core import settings
from app.repositories.base import VectorRepository
from app.services.index_service import IndexService
from app.services.version_manager import _canonical_sha256, atomic_write_json


class SnapshotService:
    """Service for handling database snapshots (save/load operations)."""

    def __init__(
        self, repository: VectorRepository, index_service: IndexService
    ) -> None:
        self.repository = repository
        self.index_service = index_service
        self.logger = logging.getLogger(self.__class__.__name__)
        self._data_dir = settings.data_dir
        self._save_lock = Lock()
        self._seq = 0

    def save(self, path: Optional[Path] = None, name: Optional[str] = None) -> Path:
        """Save database snapshot atomically to disk with SHA-256 checksum."""
        with self._save_lock:
            if path is None:
                while True:
                    self._seq += 1
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    candidate = (
                        self._data_dir
                        / f"snapshot_{timestamp}_{self._seq:04d}_{uuid4().hex[:6]}.json"
                    )
                    if not candidate.exists():
                        path = candidate
                        break

            snapshot_data = self.repository.snapshot()
            index_metadata = self.index_service.get_index_metadata()

            data: dict[str, Any] = {
                **snapshot_data,
                "indices": index_metadata,
                "name": name.strip() if name and name.strip() else path.stem,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            data["checksum_sha256"] = _canonical_sha256(data)

            atomic_write_json(path, data)
            self.logger.info("Database saved atomically to %s", path)
            return path

    def load(self, path: Optional[Path] = None) -> None:
        """Load database snapshot from disk and rebuild indices cleanly."""
        path = path or self._data_dir / "snapshot.json"

        if not path.exists():
            self.logger.info("No snapshot found at %s", path)
            return

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.repository.load_snapshot(data)
            self.index_service.clear_all()
            index_metadata = data.get("indices", {})
            self.index_service.rebuild_indices(index_metadata)
            self.logger.info("Database loaded from %s", path)
        except Exception as e:
            self.logger.error("Failed to load database: %s", e)
            raise
