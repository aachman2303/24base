"""Pytest session isolation for MemCloud DATA_DIR and service container."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Iterator

import pytest

_ISOLATED_DATA_DIR: Path | None = None


def _pick_temp_base() -> str | None:
    for candidate in (os.environ.get("TEMP"), os.environ.get("TMP"), r"D:\.tmp"):
        if candidate:
            p = Path(candidate)
            try:
                p.mkdir(parents=True, exist_ok=True)
                return str(p)
            except OSError:
                continue
    return None


def pytest_configure(config: pytest.Config) -> None:
    """Isolate settings.data_dir before test modules import app.main / TestClient."""
    global _ISOLATED_DATA_DIR
    base = _pick_temp_base()
    tmp_dir = Path(tempfile.mkdtemp(prefix="memcloud_pytest_", dir=base)).resolve()
    _ISOLATED_DATA_DIR = tmp_dir

    os.environ["DATA_DIR"] = str(tmp_dir)

    from app.core.config import settings
    from app.repositories.memory import InMemoryRepository
    from app.services.container import reset_service_cache, set_repository

    settings.data_dir = tmp_dir
    settings.__post_init__()
    set_repository(InMemoryRepository(spill_dir=tmp_dir / "spill"))
    reset_service_cache()


def pytest_unconfigure(config: pytest.Config) -> None:
    """Remove temporary pytest DATA_DIR after test session finishes."""
    global _ISOLATED_DATA_DIR
    from app.services.container import reset_service_cache

    reset_service_cache()
    if _ISOLATED_DATA_DIR is not None and _ISOLATED_DATA_DIR.exists():
        shutil.rmtree(_ISOLATED_DATA_DIR, ignore_errors=True)
    _ISOLATED_DATA_DIR = None


@pytest.fixture(scope="session", autouse=True)
def isolated_data_dir() -> Iterator[Path]:
    """Expose isolated DATA_DIR path for the test session."""
    assert _ISOLATED_DATA_DIR is not None
    yield _ISOLATED_DATA_DIR
