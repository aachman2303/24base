"""Comprehensive tests for MemCloud (PS-10) and all audited bug fixes."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.services import get_service

client = TestClient(app)


def _create_lib_doc(name: str = "ps10-lib") -> tuple[str, str]:
    lib = client.post("/libraries/", json={"name": name, "metadata": {"env": "test"}})
    assert lib.status_code == 201
    lib_id = lib.json()["id"]
    doc = client.post(
        f"/libraries/{lib_id}/documents",
        json={"title": "doc-1", "metadata": {"owner": "qa"}},
    )
    assert doc.status_code == 201
    return lib_id, doc.json()["id"]


def test_single_get_document_and_chunk_and_clear_metadata():
    lib_id, doc_id = _create_lib_doc("single-get-lib")

    # Single GET document
    r = client.get(f"/libraries/{lib_id}/documents/{doc_id}")
    assert r.status_code == 200
    assert r.json()["id"] == doc_id

    # Clear metadata with explicit {}
    r = client.patch(f"/libraries/{lib_id}/documents/{doc_id}", json={"metadata": {}})
    assert r.status_code == 200
    assert r.json()["metadata"] == {}

    # Create chunk and fetch single chunk
    cr = client.post(
        f"/libraries/{lib_id}/chunks",
        json={
            "document_id": doc_id,
            "text": "hello memcloud",
            "embedding": [1.0, 0.0, 0.0],
            "metadata": {"lang": "en"},
        },
    )
    assert cr.status_code == 201
    chunk_id = cr.json()["id"]

    gr = client.get(f"/libraries/{lib_id}/chunks/{chunk_id}")
    assert gr.status_code == 200
    assert gr.json()["id"] == chunk_id

    # Clear chunk metadata with explicit {}
    pr = client.patch(
        f"/libraries/{lib_id}/chunks/{chunk_id}", json={"metadata": {}}
    )
    assert pr.status_code == 200
    assert pr.json()["metadata"] == {}


def test_validation_rejects_nan_and_blank_strings():
    r = client.post("/libraries/", json={"name": "   "})
    assert r.status_code == 422

    lib_id, doc_id = _create_lib_doc("nan-lib")
    r = client.post(
        f"/libraries/{lib_id}/chunks",
        json={"document_id": doc_id, "text": "   ", "embedding": [1.0, 0.0]},
    )
    assert r.status_code == 422

    # Send raw JSON with stringified check isn't valid JSON for NaN; test via DTO directly
    from pydantic import ValidationError

    from app.domain.dto import CreateChunkDTO

    try:
        CreateChunkDTO(
            document_id=doc_id, text="valid", embedding=[1.0, float("nan")]
        )
        raise AssertionError("Expected ValidationError for NaN")
    except ValidationError:
        pass


def test_unknown_library_returns_404():
    missing = "nonexistent-lib-xyz"
    assert client.get(f"/libraries/{missing}/documents").status_code == 404
    assert client.get(f"/libraries/{missing}/chunks").status_code == 404
    assert client.get(f"/libraries/{missing}/index").status_code == 404
    assert (
        client.put(
            f"/libraries/{missing}/index",
            json={"algorithm": "linear", "metric": "cosine"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/libraries/{missing}/chunks/search",
            json={"vector": [1.0, 0.0], "k": 1},
        ).status_code
        == 404
    )


def test_index_auto_rebuilds_after_chunk_mutations():
    lib_id, doc_id = _create_lib_doc("auto-rebuild-lib")
    c1 = client.post(
        f"/libraries/{lib_id}/chunks",
        json={"document_id": doc_id, "text": "first", "embedding": [1.0, 0.0, 0.0]},
    ).json()["id"]
    client.put(
        f"/libraries/{lib_id}/index",
        json={"algorithm": "kdtree", "metric": "euclidean"},
    )

    # Insert closer vector AFTER building index — must show up automatically!
    c2 = client.post(
        f"/libraries/{lib_id}/chunks",
        json={"document_id": doc_id, "text": "second", "embedding": [0.0, 1.0, 0.0]},
    ).json()["id"]

    # Index reports dirty before next search
    info = client.get(f"/libraries/{lib_id}/index").json()
    assert info["dirty"] is True

    # Search rebuilds transparently keeping kdtree/euclidean
    sr = client.post(
        f"/libraries/{lib_id}/chunks/search",
        json={"vector": [0.0, 1.0, 0.0], "k": 1, "use_cache": False},
    )
    assert sr.status_code == 200
    assert sr.json()["results"][0]["chunk_id"] == c2
    assert sr.json()["query_plan"]["algorithm"] == "kdtree"
    assert sr.json()["query_plan"]["index_rebuilt"] is True

    # Delete c2 and verify c1 is returned next
    client.delete(f"/libraries/{lib_id}/chunks/{c2}")
    sr2 = client.post(
        f"/libraries/{lib_id}/chunks/search",
        json={"vector": [0.0, 1.0, 0.0], "k": 1, "use_cache": False},
    )
    assert sr2.status_code == 200
    assert sr2.json()["results"][0]["chunk_id"] == c1


def test_metadata_exact_fallback_handles_selective_filter():
    lib_id, doc_id = _create_lib_doc("selective-filter-lib")
    # Insert 25 vectors pointing at [1,0] with tag="other"
    for i in range(25):
        client.post(
            f"/libraries/{lib_id}/chunks",
            json={
                "document_id": doc_id,
                "text": f"other-{i}",
                "embedding": [1.0, 0.01 * i],
                "metadata": {"tag": "other"},
            },
        )
    # Insert 2 target vectors further away with tag="rare"
    rare_ids = set()
    for i in range(2):
        r = client.post(
            f"/libraries/{lib_id}/chunks",
            json={
                "document_id": doc_id,
                "text": f"rare-{i}",
                "embedding": [-1.0, 0.1 * i],
                "metadata": {"tag": "rare"},
            },
        )
        rare_ids.add(r.json()["id"])

    client.put(
        f"/libraries/{lib_id}/index",
        json={"algorithm": "linear", "metric": "cosine"},
    )
    # k=2 means capped post-filter query_k=12 would miss all rare chunks without fallback!
    sr = client.post(
        f"/libraries/{lib_id}/chunks/search",
        json={
            "vector": [1.0, 0.0],
            "k": 2,
            "metadata_filters": {"tag": "rare"},
            "filter_mode": "auto",
            "use_cache": False,
        },
    )
    assert sr.status_code == 200
    got_ids = {item["chunk_id"] for item in sr.json()["results"]}
    assert got_ids == rare_ids
    assert sr.json()["query_plan"]["fallback_used"] is True


def test_snapshot_path_traversal_blocked_and_name_persisted():
    r = client.get("/admin/snapshots/..%2F..%2Fetc%2Fpasswd")
    assert r.status_code in (400, 404)
    r = client.post("/admin/snapshots/bad..id/restore")
    assert r.status_code == 400

    cr = client.post("/admin/snapshots", json={"name": "hackathon-checkpoint"})
    assert cr.status_code == 201
    snap = cr.json()
    assert snap["name"] == "hackathon-checkpoint"
    assert snap["checksum_sha256"]

    gr = client.get(f"/admin/snapshots/{snap['id']}")
    assert gr.status_code == 200
    assert gr.json()["name"] == "hackathon-checkpoint"

    # Cleanup
    assert client.delete(f"/admin/snapshots/{snap['id']}").status_code == 204


def test_memory_policy_rejection_and_eviction():
    service = get_service()
    orig_limit = service.memory.limit_bytes
    orig_policy = service.memory.policy
    try:
        lib_id, doc_id = _create_lib_doc("mem-test-lib")
        client.post(
            f"/libraries/{lib_id}/chunks",
            json={"document_id": doc_id, "text": "seed", "embedding": [1.0, 0.0, 0.0]},
        )
        client.put(
            f"/libraries/{lib_id}/index",
            json={"algorithm": "linear", "metric": "cosine"},
        )

        # Policy 'none' with tight limit rejects new writes with 507
        r = client.post(
            "/memcloud/memory/policy",
            json={"limit_bytes": 1024, "policy": "none"},
        )
        assert r.status_code == 200
        wr = client.post(
            f"/libraries/{lib_id}/chunks",
            json={
                "document_id": doc_id,
                "text": "overflow payload " * 10,
                "embedding": [0.0, 1.0, 0.0],
            },
        )
        assert wr.status_code == 507

        # Switch to LRU and manually evict cold index without losing data
        client.post(
            "/memcloud/memory/policy",
            json={"limit_bytes": 64 * 1024 * 1024, "policy": "lru"},
        )
        ev = client.post("/memcloud/memory/evict")
        assert ev.status_code == 200
        assert ev.json()["stats"]["evictions_total"] >= 1

        # Data is still readable and transparently re-indexed
        sr = client.post(
            f"/libraries/{lib_id}/chunks/search",
            json={"vector": [1.0, 0.0, 0.0], "k": 1},
        )
        assert sr.status_code == 200
        assert len(sr.json()["results"]) == 1
    finally:
        service.memory.configure(limit_bytes=orig_limit, policy=orig_policy)


def test_version_commit_tamper_detection_and_restart_consistency():
    lib_id, doc_id = _create_lib_doc("version-restart-lib")
    c1 = client.post(
        f"/libraries/{lib_id}/chunks",
        json={"document_id": doc_id, "text": "alpha", "embedding": [0.9, 0.1, 0.0]},
    ).json()["id"]
    client.post(
        f"/libraries/{lib_id}/chunks",
        json={"document_id": doc_id, "text": "beta", "embedding": [0.1, 0.9, 0.0]},
    )
    client.put(
        f"/libraries/{lib_id}/index",
        json={"algorithm": "linear", "metric": "cosine"},
    )

    v1 = client.post("/memcloud/versions", json={"label": "v1-stable"})
    assert v1.status_code == 201
    ver_num = v1.json()["version"]

    # Verify checksum
    ver_check = client.get(f"/memcloud/versions/{ver_num}/verify")
    assert ver_check.status_code == 200
    assert ver_check.json()["valid"] is True

    # Simulate crash + recovery and prove identical top-k results
    restart = client.post(
        "/memcloud/restart",
        json={"probe_library_id": lib_id, "probe_k": 2},
    )
    assert restart.status_code == 200
    data = restart.json()
    assert data["status"] == "recovered"
    assert data["wiped_counts_during_crash"]["chunks"] == 0
    assert data["checksum_verified"] is True
    assert data["consistency_check"]["consistent"] is True

    # Verify search still returns c1 as top match
    sr = client.post(
        f"/libraries/{lib_id}/chunks/search",
        json={"vector": [0.9, 0.1, 0.0], "k": 1, "use_cache": False},
    )
    assert sr.status_code == 200
    assert sr.json()["results"][0]["chunk_id"] == c1

    # Tamper detection test on a committed version copy
    ver_path = Path(v1.json()["path"])
    original = ver_path.read_text(encoding="utf-8")
    try:
        corrupted = json.loads(original)
        corrupted["chunks"][0]["text"] = "TAMPERED"
        ver_path.write_text(json.dumps(corrupted), encoding="utf-8")
        assert client.get(f"/memcloud/versions/{ver_num}/verify").json()["valid"] is False
        assert client.post(f"/memcloud/versions/{ver_num}/reload").status_code == 409
    finally:
        ver_path.write_text(original, encoding="utf-8")


def test_cluster_replicas_failover_and_burst():
    lib_id, doc_id = _create_lib_doc("cluster-lib")
    client.post(
        f"/libraries/{lib_id}/chunks",
        json={"document_id": doc_id, "text": "edge node", "embedding": [0.5, 0.5, 0.0]},
    )
    client.put(
        f"/libraries/{lib_id}/index",
        json={"algorithm": "linear", "metric": "cosine"},
    )
    client.post("/memcloud/versions", json={"label": "cluster-sync"})

    # Stop replica-1 and send a burst — remaining replicas serve traffic
    st = client.post("/memcloud/cluster/nodes/replica-1/stop")
    assert st.status_code == 200
    assert st.json()["node"]["status"] == "down"

    burst = client.post(
        "/memcloud/cluster/burst",
        json={
            "library_id": lib_id,
            "vector": [0.5, 0.5, 0.0],
            "k": 1,
            "requests_count": 12,
            "routing": "round_robin",
        },
    )
    assert burst.status_code == 200
    dist = burst.json()["distribution"]
    assert "replica-1" not in dist
    assert sum(dist.values()) == 12

    # Restart replica-1 and verify catch-up
    rs = client.post("/memcloud/cluster/nodes/replica-1/restart")
    assert rs.status_code == 200
    assert rs.json()["node"]["status"] == "healthy"
    assert rs.json()["node"]["lag_versions"] == 0


def test_benchmark_vs_sqlite_and_web_console():
    b = client.post(
        "/memcloud/benchmarks/run",
        json={"num_vectors": 120, "dim": 16, "num_queries": 15, "k": 5},
    )
    assert b.status_code == 200
    data = b.json()
    engines = {r["engine"] for r in data["results"]}
    assert "SQLite Disk Baseline" in engines
    assert "MemCloud Python-Linear" in engines
    assert "MemCloud Float32 SIMD" in engines
    assert "MemCloud KD-Tree" in engines
    assert "MemCloud LSH" in engines
    assert "MemCloud Query Cache" in engines
    assert data["highlights"]["linear_speedup_x"] > 0

    # Web console & static assets
    assert client.get("/").status_code == 200
    assert "MemCloud" in client.get("/").text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
