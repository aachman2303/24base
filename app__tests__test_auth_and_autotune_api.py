"""Tests for Milestone M3: API-key auth, /memcloud/autotune, HNSW API, snapshot timestamps, SDK & Postman parity."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app.api.routers.admin import _parse_created_at
from app.main import app
from app.repositories.memory import InMemoryRepository
from app.services.container import reset_service_cache, set_repository
from sdk.client import VectorDBClient


@pytest.fixture(autouse=True)
def _fresh_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMCLOUD_API_KEY", raising=False)
    set_repository(InMemoryRepository(spill_dir=tmp_path / "spill"))
    reset_service_cache()


def _create_sample_library(
    client: TestClient, headers: dict[str, str] | None = None
) -> tuple[str, str, str]:
    hdr = headers or {}
    lib_resp = client.post("/libraries/", json={"name": "m3-lib"}, headers=hdr)
    assert lib_resp.status_code == 201
    lib_id = lib_resp.json()["id"]

    doc_resp = client.post(
        f"/libraries/{lib_id}/documents",
        json={"title": "m3-doc"},
        headers=hdr,
    )
    assert doc_resp.status_code == 201
    doc_id = doc_resp.json()["id"]

    chunk_resp = client.post(
        f"/libraries/{lib_id}/chunks",
        json={
            "document_id": doc_id,
            "text": "HNSW and INT8 quantized cloud shard",
            "embedding": [1.0, 0.2, 0.0, 0.0],
            "metadata": {"category": "cloud", "region": "us-east"},
        },
        headers=hdr,
    )
    assert chunk_resp.status_code == 201
    chunk_id = chunk_resp.json()["id"]
    return lib_id, doc_id, chunk_id


def test_parse_created_at_supports_legacy_and_collision_safe_names(tmp_path: Path) -> None:
    new_snap = tmp_path / "snapshot_20261223_112233_445566_0007_a1b2c3.json"
    new_snap.write_text("{}", encoding="utf-8")
    parsed_new = _parse_created_at(new_snap)
    assert parsed_new == datetime(2026, 12, 23, 11, 22, 33, 445566)

    legacy_us = tmp_path / "snapshot_20250203_040506_789012.json"
    legacy_us.write_text("{}", encoding="utf-8")
    assert _parse_created_at(legacy_us) == datetime(2025, 2, 3, 4, 5, 6, 789012)

    legacy_sec = tmp_path / "snapshot_20250203_040506.json"
    legacy_sec.write_text("{}", encoding="utf-8")
    assert _parse_created_at(legacy_sec) == datetime(2025, 2, 3, 4, 5, 6)


def test_postman_collection_json_validity_and_route_parity() -> None:
    collection_path = Path(r"D:\vectordb\postman\memcloud.postman_collection.json")
    assert collection_path.exists()
    data = json.loads(collection_path.read_text(encoding="utf-8"))
    assert data["info"]["schema"].startswith(
        "https://schema.getpostman.com/json/collection/v2.1.0/"
    )

    var_keys = {v["key"] for v in data.get("variable", [])}
    assert {"baseUrl", "apiKey"}.issubset(var_keys)

    collected: set[tuple[str, str]] = set()

    def _walk(items: list[dict[str, Any]]) -> None:
        for item in items:
            if "item" in item:
                _walk(item["item"])
            elif "request" in item:
                req = item["request"]
                method = req["method"].upper()
                raw_url = req["url"]["raw"]
                path_part = raw_url.replace("{{baseUrl}}", "").split("?", 1)[0]
                # Normalize Postman template variables like {{libraryId}} -> {param}
                norm = re.sub(r"\{\{[^}]+\}\}", "{param}", path_part)
                collected.add((method, norm))

    _walk(data.get("item", []))

    app_routes: set[tuple[str, str]] = set()
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        if route.path == "/":
            continue
        norm_route = re.sub(r"\{[^}]+\}", "{param}", route.path)
        for m in route.methods:
            if m in ("GET", "POST", "PUT", "PATCH", "DELETE"):
                app_routes.add((m, norm_route))

    # Every route in FastAPI app should be represented in Postman collection
    # (allow parameterized action route like stop/restart to match /{param}/{param})
    missing: list[tuple[str, str]] = []
    for method, route_path in sorted(app_routes):
        if (method, route_path) in collected:
            continue
        # Special case: /memcloud/cluster/nodes/{node_id}/{action} tested with concrete /stop
        if route_path == "/memcloud/cluster/nodes/{param}/{param}" and any(
            m == "POST" and p.startswith("/memcloud/cluster/nodes/") for m, p in collected
        ):
            continue
        # Special case: /memcloud/versions/{version}/verify & reload & tamper-demo use concrete version 1
        if "/memcloud/versions/{param}/" in route_path and any(
            m == method
            and p.startswith("/memcloud/versions/1/")
            and p.endswith(route_path.split("{param}", 1)[1])
            for m, p in collected
        ):
            continue
        missing.append((method, route_path))

    assert not missing, f"Routes missing from Postman collection: {missing}"


def test_sdk_client_attaches_x_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    class _DummyResp:
        status_code = 200
        content = b'{"ok": true}'
        headers = {"Content-Type": "application/json"}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"ok": True}

    def _fake_request(method: str, url: str, **kwargs: Any) -> _DummyResp:
        captured.append({"method": method, "url": url, "headers": kwargs.get("headers")})
        return _DummyResp()

    monkeypatch.setattr("sdk.client.requests.request", _fake_request)

    client_explicit = VectorDBClient(api_key="secret-123")
    client_explicit.list_libraries()
    assert captured[-1]["headers"]["X-API-Key"] == "secret-123"

    monkeypatch.setenv("MEMCLOUD_API_KEY", "env-secret-456")
    client_env = VectorDBClient()
    client_env.autotune(memory_limit_kb=256.0)
    assert captured[-1]["headers"]["X-API-Key"] == "env-secret-456"


def test_api_key_auth_enforcement_and_open_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(app) as client:
        # 1. Open mode by default when MEMCLOUD_API_KEY is unset
        lib_id, doc_id, chunk_id = _create_sample_library(client)
        assert client.get("/admin/snapshots").status_code == 200

        # 2. Enable API-key enforcement dynamically
        monkeypatch.setenv("MEMCLOUD_API_KEY", "top-secret-key")
        auth_x = {"X-API-Key": "top-secret-key"}
        auth_bearer = {"Authorization": "Bearer top-secret-key"}
        bad_x = {"X-API-Key": "wrong-key"}

        # Open read/search/benchmark/SQL routes stay accessible without key
        assert client.get("/health").status_code == 200
        assert client.get("/libraries/").status_code == 200
        assert client.get(f"/libraries/{lib_id}").status_code == 200
        assert client.get("/memcloud/overview").status_code == 200
        assert client.get("/memcloud/memory").status_code == 200
        assert client.get("/memcloud/versions").status_code == 200
        assert client.get("/memcloud/cluster").status_code == 200
        assert (
            client.post(
                f"/libraries/{lib_id}/chunks/search",
                json={"vector": [1.0, 0.2, 0.0, 0.0], "k": 3},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/memcloud/embed-local", json={"text": "hello", "dim": 8}
            ).status_code
            == 200
        )

        # Protected endpoints reject missing (401) and wrong (403) credentials
        protected_calls: list[tuple[str, str, dict[str, Any] | None]] = [
            ("POST", "/libraries/", {"name": "blocked"}),
            ("PATCH", f"/libraries/{lib_id}", {"description": "blocked"}),
            ("POST", f"/libraries/{lib_id}/documents", {"title": "blocked"}),
            ("PATCH", f"/libraries/{lib_id}/documents/{doc_id}", {"title": "blocked"}),
            (
                "POST",
                f"/libraries/{lib_id}/chunks",
                {"document_id": doc_id, "text": "x", "embedding": [1, 0, 0, 0]},
            ),
            ("PATCH", f"/libraries/{lib_id}/chunks/{chunk_id}", {"text": "blocked"}),
            (
                "PUT",
                f"/libraries/{lib_id}/index",
                {"algorithm": "hnsw", "metric": "cosine"},
            ),
            ("DELETE", f"/libraries/{lib_id}/index", None),
            ("GET", "/admin/snapshots", None),
            ("POST", "/admin/snapshots", {"name": "s1"}),
            ("POST", "/embeddings", {"text": "hello"}),
            ("POST", "/memcloud/memory/policy", {"policy": "lru"}),
            ("POST", "/memcloud/memory/evict", None),
            ("POST", "/memcloud/memory/spill", {"max_chunks": 5}),
            ("POST", "/memcloud/versions", {"label": "v1"}),
            ("POST", "/memcloud/versions/1/tamper-demo", None),
            ("POST", "/memcloud/versions/1/reload", None),
            ("POST", "/memcloud/restart", {}),
            ("POST", "/memcloud/cluster/config", {"mode": "sync"}),
            ("POST", "/memcloud/cluster/sync", None),
            ("POST", "/memcloud/cluster/nodes/replica-1/stop", None),
            ("POST", "/memcloud/demo/seed", {"num_vectors": 30, "dim": 8}),
            ("POST", "/memcloud/autotune", {"memory_limit_kb": 512.0}),
            ("DELETE", f"/libraries/{lib_id}/chunks/{chunk_id}", None),
            ("DELETE", f"/libraries/{lib_id}/documents/{doc_id}", None),
            ("DELETE", f"/libraries/{lib_id}", None),
        ]

        for method, path, body in protected_calls:
            r_missing = client.request(method, path, json=body)
            assert r_missing.status_code == 401, f"{method} {path} returned {r_missing.status_code}"
            assert r_missing.headers.get("WWW-Authenticate") == "Bearer"

            r_wrong = client.request(method, path, json=body, headers=bad_x)
            assert r_wrong.status_code == 403, f"{method} {path} wrong key returned {r_wrong.status_code}"

            r_empty = client.request(method, path, json=body, headers={"X-API-Key": "   "})
            assert r_empty.status_code == 403

        # Valid X-API-Key and Authorization: Bearer succeed on protected routes
        assert (
            client.post("/libraries/", json={"name": "allowed-x"}, headers=auth_x).status_code
            == 201
        )
        assert (
            client.post(
                "/libraries/", json={"name": "allowed-bearer"}, headers=auth_bearer
            ).status_code
            == 201
        )

        snap_create = client.post("/admin/snapshots", json={"name": "auth-snap"}, headers=auth_x)
        assert snap_create.status_code == 201
        snap_id = snap_create.json()["id"]
        assert client.get(f"/admin/snapshots/{snap_id}", headers=auth_bearer).status_code == 200
        assert (
            client.post(f"/admin/snapshots/{snap_id}/restore", headers=auth_x).status_code
            == 200
        )
        assert (
            client.delete(f"/admin/snapshots/{snap_id}", headers=auth_bearer).status_code
            == 204
        )
        assert client.get(f"/admin/snapshots/{snap_id}").status_code == 401

        # /embeddings passes auth dependency (returns 503 if COHERE_API_KEY unset, not 401/403)
        monkeypatch.setattr("app.api.routers.embed.settings.cohere_api_key", None)
        emb_auth = client.post("/embeddings", json={"text": "test"}, headers=auth_bearer)
        assert emb_auth.status_code == 503


def test_hnsw_index_put_and_search_api() -> None:
    with TestClient(app) as client:
        lib_id, doc_id, _ = _create_sample_library(client)
        for idx, vec in enumerate(
            [
                [0.9, 0.4, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        ):
            r = client.post(
                f"/libraries/{lib_id}/chunks",
                json={
                    "document_id": doc_id,
                    "text": f"extra-chunk-{idx}",
                    "embedding": vec,
                    "metadata": {"category": "cloud"},
                },
            )
            assert r.status_code == 201

        build_res = client.put(
            f"/libraries/{lib_id}/index",
            json={"algorithm": "hnsw", "metric": "cosine"},
        )
        assert build_res.status_code == 200
        info = build_res.json()
        assert info["algorithm"] == "hnsw"
        assert info["metric"] == "cosine"
        assert info["chunk_count"] == 4

        search_res = client.post(
            f"/libraries/{lib_id}/chunks/search",
            json={"vector": [1.0, 0.2, 0.0, 0.0], "k": 2, "use_cache": False},
        )
        assert search_res.status_code == 200
        body = search_res.json()
        assert body["algorithm"] == "hnsw"
        assert body["metric"] == "cosine"
        assert len(body["results"]) == 2
        assert "hnsw" in body["query_plan"]["backend"]


def test_autotune_endpoint_cosine_euclidean_impossible_and_apply() -> None:
    with TestClient(app) as client:
        # 1. Cosine auto-tune
        res_cos = client.post(
            "/memcloud/autotune",
            json={
                "memory_limit_kb": 1024.0,
                "min_recall_pct": 90.0,
                "metric": "cosine",
                "num_vectors": 150,
                "dim": 16,
                "num_queries": 10,
                "k": 5,
            },
        )
        assert res_cos.status_code == 200
        cos_data = res_cos.json()
        assert cos_data["qualified"] is True
        assert cos_data["selected"] is not None
        assert cos_data["selected"]["metric"] == "cosine"
        assert len(cos_data["candidates"]) == 7
        by_algo = {c["algorithm"]: c for c in cos_data["candidates"]}
        assert by_algo["kdtree"]["qualifies"] is False

        # 2. Euclidean auto-tune
        res_euc = client.post(
            "/memcloud/autotune",
            json={
                "memory_limit_kb": 2048.0,
                "min_recall_pct": 90.0,
                "metric": "euclidean",
                "num_vectors": 150,
                "dim": 16,
                "num_queries": 10,
                "k": 5,
            },
        )
        assert res_euc.status_code == 200
        euc_data = res_euc.json()
        assert euc_data["qualified"] is True
        assert euc_data["selected"]["metric"] == "euclidean"

        # 3. Impossible constraint -> qualified=False + closest_fallback
        res_imp = client.post(
            "/memcloud/autotune",
            json={
                "memory_limit_kb": 0.01,
                "min_recall_pct": 99.0,
                "metric": "cosine",
                "num_vectors": 150,
                "dim": 16,
                "num_queries": 10,
                "k": 5,
            },
        )
        assert res_imp.status_code == 200
        imp_data = res_imp.json()
        assert imp_data["qualified"] is False
        assert imp_data["selected"] is None
        assert imp_data["closest_fallback"] is not None

        # 4. Missing library -> 404
        res_404 = client.post(
            "/memcloud/autotune",
            json={"library_id": "non-existent-lib"},
        )
        assert res_404.status_code == 404

        # 5. Apply winner to existing library
        lib_id, doc_id, _ = _create_sample_library(client)
        for i in range(15):
            vec = [0.0] * 4
            vec[i % 4] = 1.0
            client.post(
                f"/libraries/{lib_id}/chunks",
                json={
                    "document_id": doc_id,
                    "text": f"tune-chunk-{i}",
                    "embedding": vec,
                },
            )
        res_apply = client.post(
            "/memcloud/autotune",
            json={
                "memory_limit_kb": 1024.0,
                "min_recall_pct": 90.0,
                "metric": "cosine",
                "num_queries": 8,
                "k": 5,
                "library_id": lib_id,
                "apply_to_library": True,
            },
        )
        assert res_apply.status_code == 200
        app_data = res_apply.json()
        assert app_data["qualified"] is True
        assert app_data["applied_to_library"] is True
        assert app_data["applied_library_id"] == lib_id
        idx_info = client.get(f"/libraries/{lib_id}/index").json()
        assert idx_info["algorithm"] == app_data["selected"]["algorithm"]
        assert idx_info["metric"] == "cosine"
