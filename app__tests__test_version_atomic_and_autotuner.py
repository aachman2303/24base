"""Tests for atomic COW version swaps, startup auto-reload, test isolation, and AutoTunerService."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from app.core.config import settings
from app.core.exceptions import ResourceNotFoundException
from app.domain.models import Chunk, Document, Library
from app.repositories.memory import InMemoryRepository
from app.services.benchmark_service import hashed_text_embedding
from app.services.autotuner_service import AutoTunerService
from app.services.cluster_service import ClusterService
from app.services.index_service import IndexService
from app.services.memory_manager import MemoryManager
from app.services.query_sql import execute_memsql
from app.services.vector_service import VectorDBService
from app.services.version_manager import VersionManager


def _seed_repo_and_index(
    repo: InMemoryRepository,
    idx: IndexService,
    mem: MemoryManager,
    *,
    lib_name: str,
    num_chunks: int,
    algo: str = "vectorized",
    metric: str = "cosine",
    dim: int = 8,
) -> tuple[str, str, list[float]]:
    lib = Library(name=lib_name, embedding_dim=dim)
    repo.create_library(lib)
    mem.record_access(lib.id)

    doc = Document(library_id=lib.id, title=f"{lib_name}-doc")
    repo.create_document(doc)

    probe_vec: list[float] = [1.0] + [0.0] * (dim - 1)
    for i in range(num_chunks):
        vec = [0.0] * dim
        vec[i % dim] = 1.0
        vec[(i + 1) % dim] = 0.25 + (i % 5) * 0.05
        c = Chunk(
            document_id=doc.id,
            text=f"{lib_name}-chunk-{i}",
            embedding=vec,
            metadata={"slot": str(i % 4), "env": "prod"},
        )
        repo.create_chunk(c)
        if i == 0:
            probe_vec = list(vec)

    idx.build_index(lib.id, algo, metric)
    return lib.id, doc.id, probe_vec


def test_conftest_isolates_data_dir_from_workspace(isolated_data_dir: Path) -> None:
    workspace_data = Path(r"D:\vectordb\data").resolve()
    assert settings.data_dir.resolve() == isolated_data_dir.resolve()
    assert settings.data_dir.resolve() != workspace_data


def test_concurrent_readers_never_see_torn_state_during_reload_and_async(
    tmp_path: Path,
) -> None:
    repo = InMemoryRepository(spill_dir=tmp_path / "spill")
    idx = IndexService(repo)
    mem = MemoryManager(repo)
    vm = VersionManager(
        repo, idx, versions_dir=tmp_path / "versions", memory_manager=mem
    )

    # Commit v1 with lib_id (40 chunks) + temp_lib (5 chunks)
    lib_id, doc_id, probe_vec = _seed_repo_and_index(
        repo, idx, mem, lib_name="atomic-lib", num_chunks=40
    )
    temp_lib_id, _, _ = _seed_repo_and_index(
        repo, idx, mem, lib_name="ephemeral-lib", num_chunks=5
    )
    v1 = vm.commit(label="v1-40-chunks")["version"]

    # Mutate to v2: remove ephemeral-lib and add 20 more chunks to atomic-lib (60 total)
    repo.delete_library(temp_lib_id)
    idx.clear_index(temp_lib_id)
    for i in range(40, 60):
        vec = [0.0] * 8
        vec[i % 8] = 1.0
        vec[(i + 2) % 8] = 0.3
        repo.create_chunk(
            Chunk(
                document_id=doc_id,
                text=f"atomic-lib-chunk-{i}",
                embedding=vec,
                metadata={"slot": str(i % 4), "env": "prod"},
            )
        )
    idx.build_index(lib_id, "vectorized", "cosine")
    v2 = vm.commit(label="v2-60-chunks")["version"]

    errors: list[str] = []
    stop_event = threading.Event()
    reads_completed = 0
    reads_lock = threading.Lock()

    def locked_reader() -> None:
        nonlocal reads_completed
        while not stop_event.is_set():
            try:
                with idx.read_lock():
                    info = idx.get_index_info(lib_id)
                    if info["algorithm"] == "none":
                        errors.append("observed algorithm='none' under read_lock")
                        return
                    if info["chunk_count"] not in (40, 60):
                        errors.append(
                            f"observed unexpected chunk_count={info['chunk_count']}"
                        )
                        return
                    res = idx.search(lib_id, probe_vec, 5, use_cache=True)
                    if len(res) != 5:
                        errors.append(f"expected 5 results, got {len(res)}")
                        return
                    for cid, _ in res:
                        if repo.get_chunk(cid) is None:
                            errors.append(f"missing chunk {cid} under read_lock")
                            return
                with reads_lock:
                    reads_completed += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"locked_reader exception: {exc!r}")
                return

    def unlocked_reader() -> None:
        nonlocal reads_completed
        while not stop_event.is_set():
            try:
                info = idx.get_index_info(lib_id)
                if info["algorithm"] == "none" or info["chunk_count"] not in (40, 60):
                    errors.append(f"unlocked torn index info: {info}")
                    return
                counts = repo.counts()
                if counts["chunks"] not in (45, 60):
                    errors.append(f"unlocked torn repo counts: {counts}")
                    return
                res = idx.search(lib_id, probe_vec, 5, use_cache=False)
                if len(res) != 5:
                    errors.append(f"unlocked search returned {len(res)} results")
                    return
                with reads_lock:
                    reads_completed += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"unlocked_reader exception: {exc!r}")
                return

    threads = [
        threading.Thread(target=locked_reader, daemon=True),
        threading.Thread(target=locked_reader, daemon=True),
        threading.Thread(target=unlocked_reader, daemon=True),
    ]
    for t in threads:
        t.start()

    try:
        for step in range(8):
            target = v1 if step % 2 == 0 else v2
            if step % 3 == 0:
                fut = vm.reload_async(target)
                res = fut.result(timeout=10.0)
            else:
                res = vm.reload(target)
            assert res["version"] == target
            time.sleep(0.005)
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=5.0)

    assert not errors, f"Reader errors observed: {errors}"
    assert reads_completed >= 20

    # After reloading v2, memory manager must have pruned temp_lib_id
    vm.reload(v2)
    mem_lib_ids = {item["library_id"] for item in mem.stats()["libraries"]}
    assert temp_lib_id not in mem_lib_ids
    assert lib_id in mem_lib_ids


def test_stale_index_build_skipped_after_cow_swap(tmp_path: Path) -> None:
    repo = InMemoryRepository(spill_dir=tmp_path / "spill")
    idx = IndexService(repo)
    mem = MemoryManager(repo)
    vm = VersionManager(repo, idx, versions_dir=tmp_path / "versions", memory_manager=mem)

    lib_id, _, _ = _seed_repo_and_index(repo, idx, mem, lib_name="epoch-lib", num_chunks=12)
    v1 = vm.commit(label="v1")["version"]

    stale_epoch = idx._swap_epoch
    vm.reload(v1)
    assert idx._swap_epoch == stale_epoch + 1

    rebuilds_before = idx.rebuilds_total
    idx.build_index(lib_id, "linear", "cosine", _expected_epoch=stale_epoch)
    assert idx.rebuilds_total == rebuilds_before
    assert idx.get_index_info(lib_id)["algorithm"] == "vectorized"


def test_cluster_sync_uses_cow_atomic_swap(tmp_path: Path) -> None:
    repo = InMemoryRepository(spill_dir=tmp_path / "spill")
    idx = IndexService(repo)
    mem = MemoryManager(repo)
    lib_id, _, probe_vec = _seed_repo_and_index(
        repo, idx, mem, lib_name="cluster-cow", num_chunks=25
    )

    cluster = ClusterService(repo, idx, replica_count=2)
    cluster.on_primary_commit(1)
    for replica in cluster.replicas.values():
        assert replica.version == 1
        assert replica.repository.counts()["chunks"] == 25
        res = replica.index_service.search(lib_id, probe_vec, 3, use_cache=False)
        assert len(res) == 3


def test_startup_autoload_latest_and_corrupted_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "memcloud_data"
    versions_dir = data_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: create v1, v2, v3 on disk
    repo1 = InMemoryRepository(spill_dir=data_dir / "spill")
    idx1 = IndexService(repo1)
    mem1 = MemoryManager(repo1)
    vm1 = VersionManager(repo1, idx1, versions_dir=versions_dir, memory_manager=mem1)

    lib_id, doc_id, probe_vec = _seed_repo_and_index(
        repo1, idx1, mem1, lib_name="persist-lib", num_chunks=15
    )
    vm1.commit(label="v1")

    for i in range(15, 22):
        repo1.create_chunk(
            Chunk(
                document_id=doc_id,
                text=f"v2-chunk-{i}",
                embedding=[0.0 if j != (i % 8) else 1.0 for j in range(8)],
                metadata={"ver": "2"},
            )
        )
    idx1.build_index(lib_id, "vectorized", "cosine")
    v2_meta = vm1.commit(label="v2")

    repo1.create_chunk(
        Chunk(
            document_id=doc_id,
            text="v3-chunk",
            embedding=[1.0] + [0.0] * 7,
            metadata={"ver": "3"},
        )
    )
    idx1.build_index(lib_id, "vectorized", "cosine")
    v3_meta = vm1.commit(label="v3")

    # Tamper v3.json so checksum verification rejects it on startup
    v3_path = Path(v3_meta["path"])
    v3_data = json.loads(v3_path.read_text(encoding="utf-8"))
    v3_data["chunks"][0]["text"] = "CORRUPTED_ON_DISK"
    v3_path.write_text(json.dumps(v3_data), encoding="utf-8")

    # Phase 2: simulate fresh restart with VectorDBService using isolated settings.data_dir
    monkeypatch.setattr(settings, "data_dir", data_dir)
    monkeypatch.setenv("MEMCLOUD_AUTOLOAD_VERSION", "true")

    repo_disabled = InMemoryRepository(spill_dir=data_dir / "spill")
    svc_disabled = VectorDBService(repo=repo_disabled, autoload=False)
    assert svc_disabled.versions.current_version == 0
    assert repo_disabled.counts()["chunks"] == 0

    repo_restarted = InMemoryRepository(spill_dir=data_dir / "spill")
    svc_restarted = VectorDBService(repo=repo_restarted)
    assert svc_restarted.versions.current_version == v2_meta["version"]
    assert repo_restarted.counts()["chunks"] == 22
    assert svc_restarted.indices.get_index_info(lib_id)["algorithm"] == "vectorized"
    hits = svc_restarted.indices.search(lib_id, probe_vec, 3, use_cache=False)
    assert len(hits) == 3
    for replica in svc_restarted.cluster.replicas.values():
        assert replica.version == v2_meta["version"]
        assert replica.repository.counts()["chunks"] == 22


def test_autotuner_missing_library_raises_not_found(tmp_path: Path) -> None:
    repo = InMemoryRepository(spill_dir=tmp_path / "spill")
    idx = IndexService(repo)
    tuner = AutoTunerService(repo, idx)
    with pytest.raises(ResourceNotFoundException):
        tuner.tune(library_id="does-not-exist")


def test_autotuner_all_7_candidates_metric_enforcement_and_apply(
    tmp_path: Path,
) -> None:
    pytest.importorskip("app.vector_index.hnsw")

    repo = InMemoryRepository(spill_dir=tmp_path / "spill")
    idx = IndexService(repo)
    tuner = AutoTunerService(repo, idx)

    # 1. Cosine tune: all 7 candidates present, kdtree must be marked incompatible & qualifies=False
    res = tuner.tune(
        memory_limit_kb=1024.0,
        min_recall_pct=90.0,
        metric="cosine",
        num_vectors=200,
        dim=32,
        num_queries=15,
        k=10,
    )
    assert len(res["candidates"]) == 7
    algos = {c["algorithm"]: c for c in res["candidates"]}
    assert set(algos.keys()) == {
        "linear",
        "vectorized",
        "quantized_int8",
        "binary_hamming",
        "lsh",
        "kdtree",
        "hnsw",
    }
    assert algos["kdtree"]["qualifies"] is False
    assert "incompatible with requested metric 'cosine'" in (
        algos["kdtree"]["rejection_reason"] or ""
    )
    assert res["qualified"] is True
    assert res["selected"] is not None
    assert res["selected"]["qualifies"] is True
    assert res["selected"]["metric"] == "cosine"
    assert res["selected"]["algorithm"] != "kdtree"

    # 2. Euclidean tune: cosine-only algorithms must be rejected as incompatible
    res_euc = tuner.tune(
        memory_limit_kb=2048.0,
        min_recall_pct=90.0,
        metric="euclidean",
        num_vectors=200,
        dim=16,
        num_queries=15,
        k=10,
    )
    euc_algos = {c["algorithm"]: c for c in res_euc["candidates"]}
    for cosine_only in ("quantized_int8", "binary_hamming", "lsh"):
        assert euc_algos[cosine_only]["qualifies"] is False
        assert "incompatible with requested metric 'euclidean'" in (
            euc_algos[cosine_only]["rejection_reason"] or ""
        )
    assert res_euc["qualified"] is True
    assert res_euc["selected"]["algorithm"] in ("linear", "vectorized", "kdtree", "hnsw")

    # 3. Impossible memory constraint -> qualified=False + closest_fallback populated
    res_impossible = tuner.tune(
        memory_limit_kb=0.01,
        min_recall_pct=99.0,
        metric="cosine",
        num_vectors=200,
        dim=32,
        num_queries=10,
        k=5,
    )
    assert res_impossible["qualified"] is False
    assert res_impossible["selected"] is None
    assert res_impossible["closest_fallback"] is not None
    assert res_impossible["closest_fallback"]["metric"] == "cosine"

    # 4. Library vectors + apply_to_library=True
    mem = MemoryManager(repo)
    lib_id, _, _ = _seed_repo_and_index(
        repo, idx, mem, lib_name="autotune-target", num_chunks=60, dim=16
    )
    applied = tuner.tune(
        memory_limit_kb=1024.0,
        min_recall_pct=90.0,
        metric="cosine",
        num_queries=10,
        k=5,
        library_id=lib_id,
        apply_to_library=True,
    )
    assert applied["qualified"] is True
    assert applied["applied_to_library"] is True
    assert applied["applied_library_id"] == lib_id
    info = idx.get_index_info(lib_id)
    assert info["algorithm"] == applied["selected"]["algorithm"]
    assert info["metric"] == applied["selected"]["metric"]


def test_execute_memsql_concurrent_with_version_reload_zero_torn_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    repo = InMemoryRepository(spill_dir=tmp_path / "spill")
    svc = VectorDBService(repo=repo, autoload=False)

    lib = svc.libraries.create_library(name="memsql-cow-lib")
    doc1 = svc.documents.create_document(lib.id, title="v1-doc")
    for i in range(50):
        vec = hashed_text_embedding(f"cloud shard v1 item {i}", dim=32)
        svc.chunks.create_chunk(
            lib.id,
            doc1.id,
            text=f"v1 cloud shard {i}",
            embedding=vec,
            metadata={"category": "cloud", "region": "us-east"},
        )
    svc.indices.build_index(lib.id, "vectorized", "cosine")
    v1 = svc.versions.commit(label="memsql-v1-50")["version"]

    # Replace with 100 completely distinct chunk IDs in v2 so any index/repo mismatch drops rows
    svc.documents.delete_document(doc1.id)
    doc2 = svc.documents.create_document(lib.id, title="v2-doc")
    for i in range(100):
        vec = hashed_text_embedding(f"cloud shard v2 item {i}", dim=32)
        svc.chunks.create_chunk(
            lib.id,
            doc2.id,
            text=f"v2 cloud shard {i}",
            embedding=vec,
            metadata={"category": "cloud", "region": "us-east"},
        )
    svc.indices.build_index(lib.id, "vectorized", "cosine")
    v2 = svc.versions.commit(label="memsql-v2-100")["version"]

    sql = (
        "SELECT text, category, score FROM memsql-cow-lib "
        "SIMILAR TO 'cloud shard' WHERE category = 'cloud' LIMIT 5"
    )
    errors: list[str] = []
    stop_event = threading.Event()
    queries_ok = 0
    count_lock = threading.Lock()

    def memsql_reader() -> None:
        nonlocal queries_ok
        while not stop_event.is_set():
            try:
                res = execute_memsql(svc, sql)
                if res["row_count"] != 5:
                    errors.append(
                        f"torn read: expected row_count=5, got {res['row_count']} (plan={res['plan']})"
                    )
                    return
                with count_lock:
                    queries_ok += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"execute_memsql exception: {exc!r}")
                return

    readers = [threading.Thread(target=memsql_reader, daemon=True) for _ in range(3)]
    for t in readers:
        t.start()

    try:
        for step in range(12):
            target = v1 if step % 2 == 0 else v2
            if step % 2 == 1:
                svc.versions.reload_async(target).result(timeout=10.0)
            else:
                svc.versions.reload(target)
            time.sleep(0.002)
    finally:
        stop_event.set()
        for t in readers:
            t.join(timeout=5.0)

    assert not errors, f"MemSQL torn-read errors: {errors}"
    assert queries_ok >= 20

