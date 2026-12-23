"""MemCloud PS-10 API router: memory, versioning, restart, cluster, benchmarks, demo seed."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.exceptions import (
    ChecksumMismatchException,
    ReplicaUnavailableException,
    ResourceNotFoundException,
)
from app.core.security import require_api_key
from app.domain.dto.schemas import AutoTuneRequestDTO, AutoTuneResponseDTO
from app.services import VectorDBService, get_service
from app.services.benchmark_service import (
    CATEGORIES,
    REGIONS,
    generate_synthetic_dataset,
    hashed_text_embedding,
)
from app.services.query_sql import execute_memsql
from app.vector_index import (
    HAS_NUMPY,
    QuantizedInt8Index,
    VectorizedFloat32Index,
    cosine_similarity,
)

router = APIRouter()


class MemoryPolicyRequest(BaseModel):
    limit_bytes: Optional[int] = Field(None, ge=1024)
    policy: Optional[Literal["lru", "lfu", "none"]] = None


class CommitVersionRequest(BaseModel):
    label: Optional[str] = Field(None, max_length=120)


class RestartRequest(BaseModel):
    probe_library_id: Optional[str] = None
    probe_k: int = Field(5, ge=1, le=20)


class ClusterConfigRequest(BaseModel):
    mode: Optional[Literal["sync", "async"]] = None
    lag_ms: Optional[int] = Field(None, ge=0, le=10000)


class ClusterBurstRequest(BaseModel):
    library_id: str
    vector: list[float] = Field(..., min_length=1)
    k: int = Field(5, ge=1, le=50)
    requests_count: int = Field(20, ge=1, le=100)
    routing: Literal["round_robin", "least_loaded", "primary_only", "version_pinned"] = (
        "round_robin"
    )
    use_cache: bool = False


class BenchmarkRequest(BaseModel):
    num_vectors: int = Field(default=500, ge=50, le=50000)
    dim: int = Field(default=32, ge=4, le=256)
    num_queries: int = Field(default=40, ge=10, le=200)
    k: int = Field(default=10, ge=1, le=50)
    seed: int = Field(default=42)


class DemoSeedRequest(BaseModel):
    num_vectors: int = Field(default=240, ge=30, le=1000)
    dim: int = Field(default=32, ge=8, le=128)


class LocalEmbedRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    dim: int = Field(32, ge=4, le=256)


@router.get("/overview")
def get_overview(service: VectorDBService = Depends(get_service)) -> dict[str, Any]:
    libs = service.libraries.list_libraries()
    lib_summaries = []
    for lib in libs:
        info = service.indices.get_index_info(lib.id)
        chunks = service.repository.list_chunks(lib.id)
        docs = service.repository.list_documents(lib.id)
        lib_summaries.append(
            {
                "id": lib.id,
                "name": lib.name,
                "description": lib.description,
                "embedding_dim": lib.embedding_dim,
                "documents": len(docs),
                "chunks": len(chunks),
                "index": info,
            }
        )

    return {
        "current_version": service.versions.current_version,
        "libraries": lib_summaries,
        "memory": service.memory.stats(),
        "query_cache": service.cluster.aggregate_cache_stats(),
        "cluster": service.cluster.topology(),
        "versions_count": len(service.versions.list_versions()),
        "latest_benchmark": service.benchmarks.last_result,
        "events": service.versions.list_events(limit=20),
    }


@router.get("/memory")
def get_memory_stats(service: VectorDBService = Depends(get_service)) -> dict[str, Any]:
    return {
        **service.memory.stats(),
        "query_cache": service.cluster.aggregate_cache_stats(),
    }


@router.post("/memory/policy", dependencies=[Depends(require_api_key)])
def update_memory_policy(
    payload: MemoryPolicyRequest,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    try:
        stats = service.memory.configure(
            limit_bytes=payload.limit_bytes, policy=payload.policy
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    return {**stats, "query_cache": service.indices.get_cache_stats()}


@router.post("/memory/evict", dependencies=[Depends(require_api_key)])
def trigger_manual_eviction(
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    result = service.memory.manual_evict()
    result["query_cache"] = service.indices.get_cache_stats()
    return result


class SpillRequest(BaseModel):
    max_chunks: int = Field(default=50, ge=1, le=5000)


@router.post("/memory/spill", dependencies=[Depends(require_api_key)])
def trigger_cold_spill(
    payload: Optional[SpillRequest] = None,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    req = payload or SpillRequest()
    result = service.memory.spill_cold_vectors(max_chunks=req.max_chunks)
    result["query_cache"] = service.cluster.aggregate_cache_stats()
    return result


@router.get("/node-info")
def get_node_info(service: VectorDBService = Depends(get_service)) -> dict[str, Any]:
    """Return real OS PID, role, active version, and backend for multi-process probes."""
    total_chunks = sum(
        len(service.repository.list_chunks(lib.id))
        for lib in service.libraries.list_libraries()
    )
    return {
        "pid": os.getpid(),
        "node_id": os.getenv("MEMCLOUD_NODE_ID", "primary"),
        "role": os.getenv("MEMCLOUD_ROLE", "primary"),
        "current_version": service.versions.current_version,
        "chunks": total_chunks,
        "simd_backend": "numpy-float32-simd" if HAS_NUMPY else "array-float32-stdlib",
    }


@router.get("/cluster/live-probe")
def probe_external_replicas() -> dict[str, Any]:
    """Probe real separate-process replica URLs configured via REPLICA_URLS env var."""
    raw_urls = os.getenv("REPLICA_URLS", "").strip()
    if not raw_urls:
        return {
            "configured": False,
            "message": "Set REPLICA_URLS=http://127.0.0.1:8001,http://127.0.0.1:8002 or run scripts/run_cluster.py",
            "nodes": [],
        }
    urls = [u.strip().rstrip("/") for u in raw_urls.split(",") if u.strip()]
    results = []
    with httpx.Client(timeout=2.0) as client:
        for url in urls:
            t0 = time.perf_counter()
            try:
                r = client.get(f"{url}/memcloud/node-info")
                rtt = round((time.perf_counter() - t0) * 1000.0, 2)
                if r.status_code == 200:
                    results.append({"url": url, "reachable": True, "rtt_ms": rtt, **r.json()})
                else:
                    results.append({"url": url, "reachable": False, "rtt_ms": rtt, "status_code": r.status_code})
            except Exception as exc:  # noqa: BLE001
                results.append({"url": url, "reachable": False, "error": str(exc)})
    return {"configured": True, "nodes": results}


@router.get("/versions")
def list_versions(service: VectorDBService = Depends(get_service)) -> dict[str, Any]:
    return {
        "current_version": service.versions.current_version,
        "versions": service.versions.list_versions(),
        "events": service.versions.list_events(limit=25),
    }


@router.post(
    "/versions",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
def commit_version(
    payload: Optional[CommitVersionRequest] = None,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    label = payload.label if payload else None
    return service.versions.commit(label=label)


@router.get("/versions/diff")
def diff_versions(
    from_v: int = Query(..., ge=1),
    to_v: int = Query(..., ge=1),
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.versions.diff_versions(from_v, to_v)
    except ResourceNotFoundException as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.post(
    "/versions/{version}/tamper-demo",
    dependencies=[Depends(require_api_key)],
)
def run_tamper_demo(
    version: int, service: VectorDBService = Depends(get_service)
) -> dict[str, Any]:
    try:
        return service.versions.tamper_demo(version)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version v{version} not found",
        )


@router.get("/versions/{version}/verify")
def verify_version(
    version: int, service: VectorDBService = Depends(get_service)
) -> dict[str, Any]:
    try:
        return service.versions.verify_version(version)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version v{version} not found",
        )


@router.post(
    "/versions/{version}/reload",
    dependencies=[Depends(require_api_key)],
)
def reload_version(
    version: int, service: VectorDBService = Depends(get_service)
) -> dict[str, Any]:
    try:
        return service.versions.reload(version)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version v{version} not found",
        )
    except ChecksumMismatchException as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        )


@router.post("/restart", dependencies=[Depends(require_api_key)])
def simulate_node_restart(
    payload: Optional[RestartRequest] = None,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.versions.simulate_restart(
            probe_library_id=payload.probe_library_id if payload else None,
            probe_k=payload.probe_k if payload else 5,
        )
    except ChecksumMismatchException as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))


@router.get("/cluster")
def get_cluster_topology(
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    return service.cluster.topology()


@router.post("/cluster/config", dependencies=[Depends(require_api_key)])
def configure_cluster(
    payload: ClusterConfigRequest,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.cluster.configure_replication(
            mode=payload.mode, lag_ms=payload.lag_ms
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/cluster/sync", dependencies=[Depends(require_api_key)])
def sync_cluster(service: VectorDBService = Depends(get_service)) -> dict[str, Any]:
    sync_result = service.cluster.sync_all()
    return {**sync_result, "topology": service.cluster.topology()}


@router.post(
    "/cluster/nodes/{node_id}/{action}",
    dependencies=[Depends(require_api_key)],
)
def control_replica_node(
    node_id: str,
    action: str,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    try:
        node_info = service.cluster.set_replica_state(node_id, action)
    except KeyError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    return {"node": node_info, "topology": service.cluster.topology()}


@router.post("/cluster/burst")
def run_cluster_read_burst(
    payload: ClusterBurstRequest,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    try:
        service.libraries.get_library(payload.library_id)
    except ResourceNotFoundException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library not found: {payload.library_id}",
        )

    per_node_counts: dict[str, int] = {}
    latencies: list[float] = []
    for _ in range(payload.requests_count):
        try:
            node = service.cluster.select_node(routing=payload.routing)
        except ReplicaUnavailableException as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
            )
        serving = (
            service.cluster.primary
            if node.role != "primary"
            and node.repository.get_library(payload.library_id) is None
            else node
        )
        t0 = time.perf_counter()
        serving.index_service.search_with_plan(
            payload.library_id,
            payload.vector,
            payload.k,
            use_cache=payload.use_cache,
            served_by_node=serving.node_id,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        service.cluster.record_read(serving, ms)
        latencies.append(ms)
        per_node_counts[serving.node_id] = per_node_counts.get(serving.node_id, 0) + 1

    avg_ms = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    return {
        "requests_sent": payload.requests_count,
        "routing": payload.routing,
        "distribution": per_node_counts,
        "avg_latency_ms": avg_ms,
        "topology": service.cluster.topology(),
    }


@router.post("/benchmarks/run")
def run_benchmark(
    payload: Optional[BenchmarkRequest] = None,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    req = payload or BenchmarkRequest()
    return service.benchmarks.run(
        num_vectors=req.num_vectors,
        dim=req.dim,
        num_queries=req.num_queries,
        k=req.k,
        seed=req.seed,
    )


@router.post(
    "/autotune",
    response_model=AutoTuneResponseDTO,
    dependencies=[Depends(require_api_key)],
)
def run_autotune(
    payload: Optional[AutoTuneRequestDTO] = None,
    service: VectorDBService = Depends(get_service),
) -> AutoTuneResponseDTO:
    req = payload or AutoTuneRequestDTO()
    try:
        res = service.autotuner.tune(
            memory_limit_kb=req.memory_limit_kb,
            min_recall_pct=req.min_recall_pct,
            metric=req.metric,
            num_vectors=req.num_vectors,
            dim=req.dim,
            num_queries=req.num_queries,
            k=req.k,
            seed=req.seed,
            library_id=req.library_id,
            apply_to_library=req.apply_to_library,
        )
    except ResourceNotFoundException as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    return AutoTuneResponseDTO(**res)


@router.get("/benchmarks/latest")
def get_latest_benchmark(
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    if service.benchmarks.last_result is None:
        return {"available": False, "result": None}
    return {"available": True, "result": service.benchmarks.last_result}


@router.post("/embed-local")
def embed_local(payload: LocalEmbedRequest) -> dict[str, Any]:
    return {
        "embedding": hashed_text_embedding(payload.text, dim=payload.dim),
        "dim": payload.dim,
        "provider": "local-sha256-bow",
    }


class MemSQLRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)


@router.post("/sql")
def run_memsql(
    payload: MemSQLRequest,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return execute_memsql(service, payload.query)
    except LookupError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.get("/race/stream")
def stream_live_race(
    num_vectors: int = Query(default=600, ge=100, le=2000),
    dim: int = Query(default=32, ge=8, le=128),
    num_queries: int = Query(default=30, ge=10, le=80),
    k: int = Query(default=10, ge=1, le=50),
) -> StreamingResponse:
    """Real Server-Sent Events live race: SQLite Disk vs Float32 SIMD vs INT8 SQ8 vs Cache."""

    def _event(kind: str, payload: dict[str, Any]) -> str:
        return f"event: {kind}\ndata: {json.dumps(payload)}\n\n"

    def _generate():
        ids, vectors, metadatas, texts, queries = generate_synthetic_dataset(
            num_vectors=num_vectors, dim=dim, num_queries=num_queries, seed=77
        )
        # Build all MemCloud engines upfront (and measure)
        t0 = time.perf_counter()
        simd = VectorizedFloat32Index(metric="cosine")
        simd.build(vectors, ids)
        simd_build_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        t0 = time.perf_counter()
        int8 = QuantizedInt8Index()
        int8.build(vectors, ids)
        int8_build_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        cache_map: dict[int, list[tuple[str, float]]] = {
            i: simd.query(q, k) for i, q in enumerate(queries)
        }

        with tempfile.TemporaryDirectory(prefix="memcloud_race_") as tmpdir:
            db_path = Path(tmpdir) / "race.sqlite3"
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                "CREATE TABLE chunks (id TEXT PRIMARY KEY, text TEXT, embedding TEXT, metadata TEXT)"
            )
            conn.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                [
                    (cid, txt, json.dumps(vec), json.dumps(meta))
                    for cid, txt, vec, meta in zip(ids, texts, vectors, metadatas)
                ],
            )
            conn.commit()
            sqlite_kb = round(db_path.stat().st_size / 1024.0, 2)

            yield _event(
                "start",
                {
                    "num_vectors": num_vectors,
                    "dim": dim,
                    "num_queries": num_queries,
                    "k": k,
                    "sizes_kb": {
                        "sqlite": sqlite_kb,
                        "simd": round((simd.raw_matrix_bytes() + num_vectors * 48) / 1024.0, 2),
                        "int8": round((int8.raw_quantized_bytes() + num_vectors * 16) / 1024.0, 2),
                    },
                    "build_ms": {"simd": simd_build_ms, "int8": int8_build_ms},
                },
            )

            totals = {"sqlite": 0.0, "simd": 0.0, "int8": 0.0, "cache": 0.0}
            for i, q in enumerate(queries, start=1):
                # 1. SQLite disk scan
                ts = time.perf_counter()
                rows = conn.execute("SELECT id, embedding FROM chunks").fetchall()
                scored = [(rid, cosine_similarity(q, json.loads(emb))) for rid, emb in rows]
                scored.sort(key=lambda x: x[1], reverse=True)
                _ = scored[:k]
                dt_sql = (time.perf_counter() - ts) * 1000.0
                totals["sqlite"] += dt_sql

                # 2. MemCloud Float32 SIMD
                ts = time.perf_counter()
                _ = simd.query(q, k)
                dt_simd = (time.perf_counter() - ts) * 1000.0
                totals["simd"] += dt_simd

                # 3. MemCloud INT8 SQ8
                ts = time.perf_counter()
                _ = int8.query(q, k)
                dt_int8 = (time.perf_counter() - ts) * 1000.0
                totals["int8"] += dt_int8

                # 4. MemCloud Query Cache
                ts = time.perf_counter()
                _ = cache_map[i - 1]
                dt_cache = (time.perf_counter() - ts) * 1000.0
                totals["cache"] += dt_cache

                yield _event(
                    "tick",
                    {
                        "query": i,
                        "total_queries": num_queries,
                        "cumulative_ms": {
                            k_name: round(v, 3) for k_name, v in totals.items()
                        },
                        "last_ms": {
                            "sqlite": round(dt_sql, 3),
                            "simd": round(dt_simd, 4),
                            "int8": round(dt_int8, 4),
                            "cache": round(dt_cache, 5),
                        },
                    },
                )
            conn.close()

            speedup_simd = round(
                totals["sqlite"] / max(totals["simd"], 0.0001), 1
            )
            speedup_int8 = round(
                totals["sqlite"] / max(totals["int8"], 0.0001), 1
            )
            yield _event(
                "done",
                {
                    "cumulative_ms": {k_name: round(v, 3) for k_name, v in totals.items()},
                    "speedup_simd_x": speedup_simd,
                    "speedup_int8_x": speedup_int8,
                    "sqlite_kb": sqlite_kb,
                    "simd_kb": round((simd.raw_matrix_bytes() + num_vectors * 48) / 1024.0, 2),
                    "int8_kb": round((int8.raw_quantized_bytes() + num_vectors * 16) / 1024.0, 2),
                },
            )

    return StreamingResponse(_generate(), media_type="text/event-stream")


@router.post("/demo/seed", dependencies=[Depends(require_api_key)])
def seed_demo_dataset(
    payload: Optional[DemoSeedRequest] = None,
    service: VectorDBService = Depends(get_service),
) -> dict[str, Any]:
    """Seed realistic synthetic cloud datasets across 3 libraries with different indices."""
    req = payload or DemoSeedRequest()
    existing = {lib.name: lib for lib in service.libraries.list_libraries()}
    if "simd-float32-catalog" in existing and "cloud-knowledge-lsh" in existing:
        # Already seeded — return summary idempotently
        return {
            "seeded": False,
            "message": "Demo datasets already loaded",
            "libraries": [
                {
                    "id": lib.id,
                    "name": lib.name,
                    "chunks": len(service.repository.list_chunks(lib.id)),
                    "index": service.indices.get_index_info(lib.id),
                }
                for lib in service.libraries.list_libraries()
            ],
            "current_version": service.versions.current_version,
        }

    configs = [
        (
            "simd-float32-catalog",
            "Contiguous float32 SIMD matrix + O(1) inverted metadata index (cosine)",
            "vectorized",
            "cosine",
            req.num_vectors,
        ),
        (
            "cloud-knowledge-lsh",
            "Cloud infrastructure docs indexed with multi-probe LSH (cosine)",
            "lsh",
            "cosine",
            req.num_vectors,
        ),
        (
            "telemetry-kdtree",
            "Read-heavy service metrics shards indexed with KD-Tree (euclidean)",
            "kdtree",
            "euclidean",
            max(60, req.num_vectors // 2),
        ),
        (
            "security-exact-linear",
            "Audit policy corpus indexed with exact Linear scan (cosine)",
            "linear",
            "cosine",
            max(40, req.num_vectors // 3),
        ),
    ]

    created_libs = []
    for idx, (name, desc, algo, metric, count) in enumerate(configs):
        if name in existing:
            lib = existing[name]
        else:
            lib = service.libraries.create_library(
                name=name,
                description=desc,
                metadata={"dataset": "synthetic", "tier": "read-heavy"},
            )
            doc_map = {}
            for cat in CATEGORIES:
                doc = service.documents.create_document(
                    lib.id,
                    title=f"{cat.upper()} Shard Catalog",
                    description=f"Synthetic {cat} read-heavy partition",
                    metadata={"category": cat, "synthetic": "true"},
                )
                doc_map[cat] = doc.id

            _, vectors, metadatas, texts, _ = generate_synthetic_dataset(
                num_vectors=count, dim=req.dim, num_queries=10, seed=100 + idx
            )
            for i, (vec, meta, txt) in enumerate(zip(vectors, metadatas, texts)):
                cat = meta["category"]
                if algo == "linear":
                    txt = (
                        f"Policy rule {i} for {cat} in {meta['region']} "
                        f"({meta['tier']} tier) enforcing read consistency"
                    )
                elif algo == "kdtree":
                    txt = (
                        f"Metric bucket {i} ({cat}) region={meta['region']} "
                        f"p99={round(0.4 + (i % 15) * 0.12, 2)}ms tier={meta['tier']}"
                    )
                service.chunks.create_chunk(
                    lib.id,
                    doc_map[cat],
                    text=txt,
                    embedding=vec,
                    metadata=meta,
                )
        service.indices.build_index(lib.id, algo, metric)
        created_libs.append(
            {
                "id": lib.id,
                "name": lib.name,
                "algorithm": algo,
                "metric": metric,
                "chunks": count,
            }
        )

    version_meta = service.versions.commit(label="demo-seed-initial")
    return {
        "seeded": True,
        "message": "Loaded synthetic MemCloud datasets, built indices, committed version, and synced replicas",
        "libraries": created_libs,
        "categories": CATEGORIES,
        "regions": REGIONS,
        "version": version_meta,
    }
