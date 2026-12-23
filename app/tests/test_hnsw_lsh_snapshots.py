"""Tests for Milestone M1: HNSWIndex, optimized 128D LSH, Snapshot collision prevention, and 10k x 128D BenchmarkService."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app.core.constants import ALGORITHM_METRICS, DistanceMetric, IndexAlgorithm
from app.domain.models import Chunk, Document, Library
from app.repositories.memory import InMemoryRepository
from app.services.benchmark_service import BenchmarkService, generate_synthetic_dataset
from app.services.index_service import IndexService
from app.services.snapshot_service import SnapshotService
from app.vector_index import HNSWIndex, LSHIndex, VectorizedFloat32Index


def test_hnsw_constants_registered() -> None:
    assert IndexAlgorithm.HNSW.value == "hnsw"
    assert ALGORITHM_METRICS[IndexAlgorithm.HNSW] == [
        DistanceMetric.COSINE,
        DistanceMetric.EUCLIDEAN,
    ]


def test_snapshot_same_second_burst_and_concurrent_saves(tmp_path: Path) -> None:
    repo = InMemoryRepository()
    idx_svc = IndexService(repo)
    snap_svc = SnapshotService(repo, idx_svc)
    snap_svc._data_dir = tmp_path

    lib = repo.create_library(Library(name="burst-lib", embedding_dim=4))
    doc = repo.create_document(Document(library_id=lib.id, title="burst-doc"))
    repo.create_chunk(
        Chunk(
            document_id=doc.id,
            text="chunk-alpha",
            embedding=[1.0, 0.0, 0.0, 0.0],
            metadata={"env": "prod"},
        )
    )
    idx_svc.build_index(lib.id, "vectorized", "cosine")

    # Tight synchronous burst in the same second (>= 5 consecutive snapshots)
    paths: list[Path] = []
    for i in range(6):
        paths.append(snap_svc.save(name=f"burst-{i}"))

    assert len({p.name for p in paths}) == 6
    assert len({p.stem for p in paths}) == 6
    for p in paths:
        assert p.exists()
        payload = json.loads(p.read_text(encoding="utf-8"))
        assert "checksum_sha256" in payload
        assert len(payload["chunks"]) == 1

    # Concurrent threads saving simultaneously
    def _save_one(idx: int) -> Path:
        return snap_svc.save(name=f"thread-{idx}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent_paths = list(pool.map(_save_one, range(8)))

    all_paths = paths + concurrent_paths
    assert len({p.name for p in all_paths}) == 14

    # Verify snapshots are loadable/restorable into a fresh repository
    repo2 = InMemoryRepository()
    idx_svc2 = IndexService(repo2)
    snap_svc2 = SnapshotService(repo2, idx_svc2)
    snap_svc2.load(paths[-1])
    assert len(repo2.list_chunks(lib.id)) == 1
    assert idx_svc2.get_index_info(lib.id)["algorithm"] == "vectorized"


def test_hnsw_edge_cases_and_subset_query() -> None:
    # Empty build
    hnsw = HNSWIndex(metric="cosine")
    hnsw.build([], [])
    assert hnsw.size() == 0
    assert hnsw.query([1.0, 0.0, 0.0], 5) == []
    assert hnsw.estimated_bytes() > 0

    # Invalid metric
    with pytest.raises(ValueError):
        HNSWIndex(metric="manhattan")

    # Single vector + zero vectors in cosine + k bounds + dim mismatch
    hnsw.build(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.6, 0.8, 0.0]],
        ["v1", "v_zero", "v2"],
    )
    assert hnsw.size() == 3
    assert hnsw.kind() == "hnsw"
    assert hnsw.metric() == "cosine"
    assert hnsw.query([1.0, 0.0, 0.0], 0) == []
    assert hnsw.query([1.0, 0.0, 0.0], -2) == []

    res_all = hnsw.query([1.0, 0.0, 0.0], 10)
    assert len(res_all) == 3
    assert res_all[0][0] == "v1"
    score_map = dict(res_all)
    assert score_map["v_zero"] == 0.0

    # Zero query vector in cosine
    res_zero_q = hnsw.query([0.0, 0.0, 0.0], 2)
    assert len(res_zero_q) == 2
    assert all(score == 0.0 for _, score in res_zero_q)

    # Filtered subset query
    subset_res = hnsw.query_subset([1.0, 0.0, 0.0], 2, allowed_ids={"v2", "v_zero"})
    assert [cid for cid, _ in subset_res] == ["v2", "v_zero"]
    assert hnsw.query_subset([1.0, 0.0, 0.0], 2, allowed_ids=set()) == []

    # Dimensionality mismatch
    with pytest.raises(ValueError, match="dimensionality mismatch"):
        hnsw.query([1.0, 0.0], 2)


def test_hnsw_high_recall_cosine_and_euclidean() -> None:
    # 32D clustered dataset
    ids32, vecs32, _, _, q32 = generate_synthetic_dataset(
        num_vectors=500, dim=32, num_queries=25, seed=42
    )
    for metric in ("cosine", "euclidean"):
        ref = VectorizedFloat32Index(metric=metric)
        ref.build(vecs32, ids32)
        truth = [{cid for cid, _ in ref.query(q, 10)} for q in q32]

        hnsw = HNSWIndex(metric=metric, m=16, ef_construction=200, ef_search=64, seed=42)
        hnsw.build(vecs32, ids32)
        recalls = [
            len(t.intersection(cid for cid, _ in hnsw.query(q, 10))) / 10.0
            for t, q in zip(truth, q32)
        ]
        avg_recall = sum(recalls) / len(recalls)
        assert avg_recall >= 0.90, f"32D {metric} recall too low: {avg_recall:.3f}"
        assert hnsw.estimated_bytes() > 500 * 32 * 4

    # 128D clustered dataset
    ids128, vecs128, _, _, q128 = generate_synthetic_dataset(
        num_vectors=1000, dim=128, num_queries=20, seed=7
    )
    ref128 = VectorizedFloat32Index(metric="cosine")
    ref128.build(vecs128, ids128)
    truth128 = [{cid for cid, _ in ref128.query(q, 10)} for q in q128]

    hnsw128 = HNSWIndex(metric="cosine", m=16, ef_construction=100, ef_search=64, seed=7)
    hnsw128.build(vecs128, ids128)
    recalls128 = [
        len(t.intersection(cid for cid, _ in hnsw128.query(q, 10))) / 10.0
        for t, q in zip(truth128, q128)
    ]
    avg_recall128 = sum(recalls128) / len(recalls128)
    assert avg_recall128 >= 0.90, f"128D cosine recall too low: {avg_recall128:.3f}"


def test_lsh_10k_128d_and_benchmark_service() -> None:
    # Direct LSHIndex check on 10,000 x 128D
    ids, vecs, _, _, queries = generate_synthetic_dataset(
        num_vectors=10000, dim=128, num_queries=15, seed=42
    )
    lsh = LSHIndex(num_planes=8, num_tables=8, seed=42, max_probe_bits=8)
    t0 = time.perf_counter()
    lsh.build(vecs, ids)
    build_ms = (time.perf_counter() - t0) * 1000.0
    assert lsh.size() == 10000
    assert build_ms < 5000.0
    # Compact float32 matrix stored once (~5 MB) + slim index tables (~1.2 MB), far below 8x duplication
    assert lsh.estimated_bytes() < 10_000_000

    qt0 = time.perf_counter()
    res = lsh.query(queries[0], 10)
    q_ms = (time.perf_counter() - qt0) * 1000.0
    assert len(res) == 10
    assert lsh.last_candidates_scanned >= 64
    assert q_ms < 50.0

    # Full 9-engine BenchmarkService run on 10,000 x 128D
    bench = BenchmarkService()
    report = bench.run(num_vectors=10000, dim=128, num_queries=15, k=10, seed=42)
    assert report["config"]["num_vectors"] == 10000
    assert report["config"]["dim"] == 128
    assert len(report["results"]) == 9

    by_engine = {row["engine"]: row for row in report["results"]}
    assert "MemCloud HNSW" in by_engine
    assert "MemCloud LSH" in by_engine

    hnsw_row = by_engine["MemCloud HNSW"]
    assert hnsw_row["kind"] == "hnsw"
    assert hnsw_row["recall_at_k_pct"] >= 90.0

    lsh_row = by_engine["MemCloud LSH"]
    assert lsh_row["latency_p50_ms"] < 50.0
    assert lsh_row["recall_at_k_pct"] > 0.0

    highlights = report["highlights"]
    for key in (
        "linear_speedup_x",
        "simd_speedup_x",
        "simd_recall_pct",
        "simd_ram_kb",
        "ram_smaller_than_sqlite_x",
        "int8_ram_kb",
        "int8_recall_pct",
        "int8_smaller_than_sqlite_x",
        "binary_ram_kb",
        "binary_recall_pct",
        "binary_smaller_than_sqlite_x",
        "lsh_speedup_x",
        "lsh_recall_pct",
        "hnsw_speedup_x",
        "hnsw_recall_pct",
        "hnsw_ram_kb",
        "cache_speedup_x",
        "sqlite_disk_kb",
    ):
        assert key in highlights
