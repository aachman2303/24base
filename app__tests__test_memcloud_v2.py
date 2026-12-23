"""Tests for MemCloud v2 upgrades: Float32 SIMD, inverted metadata index, disk spill, and live cluster."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.services import get_service
from app.vector_index import InvertedMetadataIndex, LinearIndex, VectorizedFloat32Index

client = TestClient(app)


def test_vectorized_float32_matches_linear_and_is_compact():
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.8, 0.6, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
    ]
    ids = ["a", "b", "c", "d"]

    lin = LinearIndex(metric="cosine")
    lin.build(vectors, ids)
    vec = VectorizedFloat32Index(metric="cosine")
    vec.build(vectors, ids)

    q = [0.9, 0.2, 0.0, 0.0]
    lin_res = [cid for cid, _ in lin.query(q, 3)]
    vec_res = [cid for cid, _ in vec.query(q, 3)]
    assert vec_res == lin_res

    # Euclidean parity + subset mask
    vec_e = VectorizedFloat32Index(metric="euclidean")
    vec_e.build(vectors, ids)
    sub = vec_e.query_subset(q, 2, {"c", "d"})
    assert [cid for cid, _ in sub] == ["c", "d"]
    assert vec_e.last_candidates_scanned == 2

    # 4 vectors * 4 dims * 4 bytes/float32 = 64 bytes raw payload
    assert vec.raw_matrix_bytes() == 64


def test_inverted_metadata_index_rich_predicates():
    inv = InvertedMetadataIndex()
    inv.rebuild(
        [
            ("c1", {"region": "us-east", "category": "cloud", "latency": "12"}),
            ("c2", {"region": "us-west", "category": "edge", "latency": "45"}),
            ("c3", {"region": "eu-west", "category": "storage", "latency": "8"}),
            ("c4", {"region": "ap-south", "category": "cloud", "latency": "30"}),
        ]
    )

    m, touched = inv.filter_ids(exact_filters={"category": "cloud"})
    assert m == {"c1", "c4"} and touched == 1

    m, _ = inv.filter_ids(predicates=[{"field": "region", "op": "prefix", "value": "us-"}])
    assert m == {"c1", "c2"}

    m, _ = inv.filter_ids(predicates=[{"field": "category", "op": "in", "value": ["edge", "storage"]}])
    assert m == {"c2", "c3"}

    m, _ = inv.filter_ids(predicates=[{"field": "latency", "op": "lt", "value": 20}])
    assert m == {"c1", "c3"}

    m, _ = inv.filter_ids(predicates=[{"field": "region", "op": "ne", "value": "us-east"}])
    assert m == {"c2", "c3", "c4"}

    m, _ = inv.filter_ids(predicates=[{"field": "region", "op": "contains", "value": "west"}])
    assert m == {"c2", "c3"}

    inv.remove("c1")
    m, _ = inv.filter_ids(exact_filters={"category": "cloud"})
    assert m == {"c4"}


def test_hybrid_search_api_uses_inverted_pre_simd():
    lib = client.post("/libraries/", json={"name": "simd-hybrid-lib"}).json()
    lib_id = lib["id"]
    doc_id = client.post(
        f"/libraries/{lib_id}/documents", json={"title": "doc"}
    ).json()["id"]

    rows = [
        ("east-cloud", [1.0, 0.0, 0.0, 0.0], {"region": "us-east", "tier": "hot"}),
        ("west-cloud", [0.9, 0.1, 0.0, 0.0], {"region": "us-west", "tier": "warm"}),
        ("eu-edge", [0.0, 1.0, 0.0, 0.0], {"region": "eu-west", "tier": "hot"}),
    ]
    for txt, emb, meta in rows:
        r = client.post(
            f"/libraries/{lib_id}/chunks",
            json={"document_id": doc_id, "text": txt, "embedding": emb, "metadata": meta},
        )
        assert r.status_code == 201

    idx = client.put(
        f"/libraries/{lib_id}/index",
        json={"algorithm": "vectorized", "metric": "cosine"},
    )
    assert idx.status_code == 200
    assert idx.json()["algorithm"] == "vectorized"
    assert "region" in idx.json()["inverted_fields"]
    assert idx.json()["posting_lists_count"] >= 4

    # Rich predicate search: region prefix 'us-' AND tier == 'hot' -> only east-cloud
    sr = client.post(
        f"/libraries/{lib_id}/chunks/search",
        json={
            "vector": [0.9, 0.1, 0.0, 0.0],
            "k": 5,
            "metadata_filters": {"tier": "hot"},
            "where": [{"field": "region", "op": "prefix", "value": "us-"}],
            "use_cache": False,
        },
    )
    assert sr.status_code == 200
    data = sr.json()
    assert [it["text"] for it in data["results"]] == ["east-cloud"]
    qp = data["query_plan"]
    assert qp["filter_mode"] == "inverted_pre_simd"
    assert qp["posting_lists_touched"] >= 2
    assert qp["filter_matched_count"] == 1
    assert "float32" in qp["backend"]


def test_cold_chunk_disk_spill_and_transparent_reload():
    lib = client.post("/libraries/", json={"name": "spill-lib"}).json()
    lib_id = lib["id"]
    doc_id = client.post(
        f"/libraries/{lib_id}/documents", json={"title": "doc"}
    ).json()["id"]

    c_ids = []
    for i in range(6):
        r = client.post(
            f"/libraries/{lib_id}/chunks",
            json={
                "document_id": doc_id,
                "text": f"cold-chunk-{i}",
                "embedding": [1.0 if j == (i % 4) else 0.0 for j in range(4)],
                "metadata": {"slot": str(i)},
            },
        )
        assert r.status_code == 201
        c_ids.append(r.json()["id"])

    client.put(
        f"/libraries/{lib_id}/index",
        json={"algorithm": "vectorized", "metric": "cosine"},
    )

    # Spill cold vectors to .f32 binary files on disk
    sp = client.post("/memcloud/memory/spill", json={"max_chunks": 200})
    assert sp.status_code == 200
    assert sp.json()["spilled_count"] >= 6
    assert sp.json()["stats"]["spill"]["spilled_chunks"] >= 6
    assert sp.json()["stats"]["spill"]["spill_bytes_on_disk"] > 0

    # Transparent fault-in on next search — zero data loss!
    sr = client.post(
        f"/libraries/{lib_id}/chunks/search",
        json={"vector": [1.0, 0.0, 0.0, 0.0], "k": 2, "use_cache": False},
    )
    assert sr.status_code == 200
    assert len(sr.json()["results"]) == 2
    assert get_service().repository.spill_stats()["spill_reloads_total"] >= 6


def test_benchmark_ablation_ladder_beats_sqlite_ram_and_speed():
    r = client.post(
        "/memcloud/benchmarks/run",
        json={"num_vectors": 400, "dim": 32, "num_queries": 30, "k": 10},
    )
    assert r.status_code == 200
    data = r.json()
    engines = {item["engine"]: item for item in data["results"]}
    assert "MemCloud Float32 SIMD" in engines
    assert "MemCloud Python-Linear" in engines
    simd = engines["MemCloud Float32 SIMD"]
    sqlite = engines["SQLite Disk Baseline"]

    assert simd["recall_at_k_pct"] == 100.0
    assert simd["latency_p50_ms"] < sqlite["latency_p50_ms"]
    assert simd["memory_kb"] < sqlite["memory_kb"]
    assert data["highlights"]["ram_smaller_than_sqlite_x"] > 1.0


def test_node_info_and_health_expose_pid_and_simd():
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert isinstance(h["pid"], int) and h["pid"] > 0
    assert "float32" in h["simd_backend"]

    ni = client.get("/memcloud/node-info").json()
    assert ni["pid"] == h["pid"]
    assert "current_version" in ni

    pr = client.get("/memcloud/cluster/live-probe").json()
    assert "configured" in pr
