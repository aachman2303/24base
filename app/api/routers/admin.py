import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.core.security import require_api_key
from app.services import VectorDBService, get_service
from app.services.version_manager import _canonical_sha256

router = APIRouter()

_SAFE_SNAPSHOT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _resolve_snapshot_path(data_dir: Path, snapshot_id: str) -> Path:
    """Validate snapshot_id and confine resolved path strictly inside data_dir."""
    if not _SAFE_SNAPSHOT_ID.match(snapshot_id) or ".." in snapshot_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid snapshot identifier: {snapshot_id!r}",
        )
    filename = snapshot_id if snapshot_id.endswith(".json") else f"{snapshot_id}.json"
    base = data_dir.resolve()
    resolved = (base / filename).resolve()
    try:
        resolved.relative_to(base)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Snapshot path escapes data directory",
        )
    return resolved


def _read_snapshot_meta(file_path: Path) -> tuple[str, str, Optional[str]]:
    """Return (snapshot_id, display_name, sha256) safely from a snapshot file."""
    snap_id = file_path.stem
    name = snap_id
    checksum: Optional[str] = None
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        name = raw.get("name") or snap_id
        checksum = raw.get("checksum_sha256")
    except Exception:  # noqa: BLE001
        pass
    return snap_id, name, checksum


_SNAPSHOT_TS_PATTERN = re.compile(
    r"^snapshot_(\d{8}_\d{6}(?:_\d{6})?)(?:_.*)?$"
)


def _parse_created_at(file_path: Path) -> datetime:
    match = _SNAPSHOT_TS_PATTERN.match(file_path.stem)
    if match:
        ts = match.group(1)
        for fmt in ("%Y%m%d_%H%M%S_%f", "%Y%m%d_%H%M%S"):
            try:
                return datetime.strptime(ts, fmt)
            except ValueError:
                continue
    return datetime.fromtimestamp(file_path.stat().st_mtime)


class SnapshotDTO(BaseModel):
    """Represents a database snapshot."""

    id: str = Field(..., description="Unique snapshot identifier")
    name: str = Field(..., description="Snapshot name")
    path: str = Field(..., description="Snapshot file path")
    created_at: datetime = Field(..., description="Creation timestamp")
    size_bytes: Optional[int] = Field(None, description="Snapshot size in bytes")
    checksum_sha256: Optional[str] = Field(None, description="SHA-256 content checksum")


class CreateSnapshotDTO(BaseModel):
    """Request to create a new snapshot."""

    name: Optional[str] = Field(None, max_length=120, description="Optional snapshot name")


class RestoreSnapshotDTO(BaseModel):
    """Response for snapshot restore operation."""

    status: str = Field(..., description="Restore operation status")
    message: str = Field(..., description="Detailed status message")


class SnapshotListDTO(BaseModel):
    """List of available snapshots."""

    snapshots: list[SnapshotDTO] = Field(..., description="Available snapshots")
    total: int = Field(..., description="Total number of snapshots")


@router.get(
    "/snapshots",
    response_model=SnapshotListDTO,
    dependencies=[Depends(require_api_key)],
)
def list_snapshots(service: VectorDBService = Depends(get_service)) -> SnapshotListDTO:
    data_dir = Path(service.snapshots._data_dir)
    snapshot_files = list(data_dir.glob("snapshot_*.json"))

    snapshots = []
    for file_path in sorted(snapshot_files, reverse=True):
        snap_id, display_name, checksum = _read_snapshot_meta(file_path)
        snapshots.append(
            SnapshotDTO(
                id=snap_id,
                name=display_name,
                path=str(file_path),
                created_at=_parse_created_at(file_path),
                size_bytes=file_path.stat().st_size,
                checksum_sha256=checksum,
            )
        )

    return SnapshotListDTO(snapshots=snapshots, total=len(snapshots))


@router.post(
    "/snapshots",
    response_model=SnapshotDTO,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
def create_snapshot(
    payload: Optional[CreateSnapshotDTO] = None,
    service: VectorDBService = Depends(get_service),
) -> SnapshotDTO:
    custom_name = payload.name.strip() if payload and payload.name else None
    path = service.snapshots.save(name=custom_name)
    snap_id, display_name, checksum = _read_snapshot_meta(path)

    return SnapshotDTO(
        id=snap_id,
        name=display_name,
        path=str(path),
        created_at=datetime.now(),
        size_bytes=path.stat().st_size if path.exists() else None,
        checksum_sha256=checksum,
    )


@router.get(
    "/snapshots/{snapshot_id}",
    response_model=SnapshotDTO,
    dependencies=[Depends(require_api_key)],
)
def get_snapshot(
    snapshot_id: str, service: VectorDBService = Depends(get_service)
) -> SnapshotDTO:
    data_dir = Path(service.snapshots._data_dir)
    snapshot_path = _resolve_snapshot_path(data_dir, snapshot_id)

    if not snapshot_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Snapshot not found: {snapshot_id}",
        )

    snap_id, display_name, checksum = _read_snapshot_meta(snapshot_path)
    return SnapshotDTO(
        id=snap_id,
        name=display_name,
        path=str(snapshot_path),
        created_at=_parse_created_at(snapshot_path),
        size_bytes=snapshot_path.stat().st_size,
        checksum_sha256=checksum,
    )


@router.post(
    "/snapshots/{snapshot_id}/restore",
    response_model=RestoreSnapshotDTO,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
def restore_snapshot(
    snapshot_id: str, service: VectorDBService = Depends(get_service)
) -> RestoreSnapshotDTO:
    data_dir = Path(service.snapshots._data_dir)
    snapshot_path = _resolve_snapshot_path(data_dir, snapshot_id)

    if not snapshot_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Snapshot not found: {snapshot_id}",
        )

    # Verify integrity when checksum is present
    try:
        raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
        expected = raw.get("checksum_sha256")
        if expected and _canonical_sha256(raw) != expected:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Snapshot checksum mismatch for {snapshot_id}",
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to read snapshot: {str(e)}",
        )

    try:
        service.snapshots.load(snapshot_path)
        return RestoreSnapshotDTO(
            status="completed",
            message=f"Database restored from snapshot: {snapshot_id}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to restore snapshot: {str(e)}",
        )


@router.delete(
    "/snapshots/{snapshot_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_api_key)],
)
def delete_snapshot(
    snapshot_id: str, service: VectorDBService = Depends(get_service)
) -> None:
    data_dir = Path(service.snapshots._data_dir)
    snapshot_path = _resolve_snapshot_path(data_dir, snapshot_id)

    if not snapshot_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Snapshot not found: {snapshot_id}",
        )

    try:
        snapshot_path.unlink()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete snapshot: {str(e)}",
        )
