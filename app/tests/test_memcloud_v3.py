"""Tests for MemCloud v3 showstoppers: INT8 SQ8, 1-Bit Hamming, MemSQL, Diff, Tamper Demo, SSE Race."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.services.benchmark_service import generate_synthetic_dataset
from app.vector_index import BinaryHammingIndex, LinearIndex, QuantizedInt8Index

client = TestClient(app)


def test_int8_and_binary_hamming_compression_and_recall():
    ids, vectors, _, _, queries = generate_synthetic_dataset(
        num_vectors=200, dim=32, num_queries=20, seed=99
    )
    lin = LinearIndex(metric="cosine")
    lin.build(vectors, ids)
    truth = [{cid for cid, _ in lin.query(q, 10)} for q in queries]

    int8 = QuantizedInt8Index()
    int8.build(vectors, ids)
    int8_recalls = [
        len(t.intersection(cid for cid, _ in int8.query(q, 10))) / 10.0
        for t, q in zip(truth, queries)
    ]
    avg_int8_recall = sum(int8_recalls) / len(int8_recalls)
    assert avg_int8_recall >= 0.90
    # 200 * 32 * 1 byte + 200 * 4 bytes scales = 7200 bytes (vs 25,600 bytes float32!)
    assert int8.raw_quantized_bytes() == 200 * 32 + 200 * 4

    bh = BinaryHammingIndex()
    bh.build(vectors, ids)
    bh_res = bh.query(queries[0], 5)
    assert len(bh_res) == 5
    # 200 * (32 / 8) bytes = 800 bytes total! (32x smaller than float32!)
    assert bh.raw_binary_bytes() == 200 * 4


def test_memsql_hybrid_and_groupby_and_errors():
    lib = client.post("/libraries/", json={"name": "memsql-test-lib"}).json()
    lib_id = lib["id"]
    doc_id = client.post(
        f"/libraries/{lib_id}/documents", json={"title": "doc"}
    ).json()["id"]

    data = [
        ("us east cloud node", [1.0, 0.0, 0.0, 0.0], {"region": "us-east", "category": "cloud", "tier": "hot"}),
        ("eu west storage node", [0.0, 1.0, 0.0, 0.0], {"region": "eu-west", "category": "storage", "tier": "warm"}),
        ("us west cloud node", [0.9, 0.1, 0.0, 0.0], {"region": "us-west", "category": "cloud", "tier": "hot"}),
    ]
    for txt, emb, meta in data:
        r = client.post(
            f"/libraries/{lib_id}/chunks",
            json={"document_id": doc_id, "text": txt, "embedding": emb, "metadata": meta},
        )
        assert r.status_code == 201

    client.put(
        f"/libraries/{lib_id}/index",
        json={"algorithm": "quantized_int8", "metric": "cosine"},
    )

    # Hybrid Vector + SQL query
    r = client.post(
        "/memcloud/sql",
        json={
            "query": (
                "SELECT text, region, score FROM memsql-test-lib "
                "SIMILAR TO 'cloud node' WHERE region LIKE 'us-%' AND tier = 'hot' LIMIT 5"
            )
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["row_count"] == 2
    assert body["plan"]["filter_mode"] == "inverted_pre_int8"

    # GROUP BY aggregation
    g = client.post(
        "/memcloud/sql",
        json={"query": "SELECT category, COUNT(*) FROM memsql-test-lib GROUP BY category"},
    )
    assert g.status_code == 200
    counts = {row["category"]: row["count"] for row in g.json()["rows"]}
    assert counts == {"cloud": 2, "storage": 1}

    # Invalid syntax -> 400; missing library -> 404
    assert client.post("/memcloud/sql", json={"query": "DROP TABLE foo"}).status_code == 400
    assert (
        client.post(
            "/memcloud/sql", json={"query": "SELECT * FROM no-such-lib LIMIT 1"}
        ).status_code
        == 404
    )


def test_version_diff_and_bitflip_tamper_demo():
    lib = client.post("/libraries/", json={"name": "diff-lib"}).json()
    lib_id = lib["id"]
    doc_id = client.post(
        f"/libraries/{lib_id}/documents", json={"title": "d1"}
    ).json()["id"]
    client.post(
        f"/libraries/{lib_id}/chunks",
        json={"document_id": doc_id, "text": "v1-chunk", "embedding": [1.0, 0.0]},
    )
    v1 = client.post("/memcloud/versions", json={"label": "diff-v1"}).json()["version"]

    client.post(
        f"/libraries/{lib_id}/chunks",
        json={"document_id": doc_id, "text": "v2-added", "embedding": [0.0, 1.0]},
    )
    v2 = client.post("/memcloud/versions", json={"label": "diff-v2"}).json()["version"]

    diff = client.get(f"/memcloud/versions/diff?from_v={v1}&to_v={v2}")
    assert diff.status_code == 200
    assert diff.json()["chunks"]["added_count"] == 1

    tamper = client.post(f"/memcloud/versions/{v2}/tamper-demo")
    assert tamper.status_code == 200
    tdata = tamper.json()
    assert tdata["tamper_detected"] is True
    assert tdata["original_intact"] is True
    assert tdata["http_status_on_reload"] == 409
    assert client.get(f"/memcloud/versions/{v2}/verify").json()["valid"] is True


def test_live_race_sse_stream():
    with client.stream(
        "GET", "/memcloud/race/stream?num_vectors=120&dim=16&num_queries=10&k=5"
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body = "".join(resp.iter_text())
    assert "event: start" in body
    assert "event: tick" in body
    assert "event: done" in body
    assert "speedup_simd_x" in body
