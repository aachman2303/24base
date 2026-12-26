<div align="center">

<!-- 24base Banner -->
<img src="./assets/banner.jpg" alt="24base Banner" width="100%" />

# 24base

*Self-tuning in-memory vector engine that beats disk on speed and size.*

[![Version](https://img.shields.io/badge/version-2.0.0-1B365D.svg)](./app/main.py)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](./Dockerfile)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.116.1-009688.svg)](./requirements.txt)
[![NumPy](https://img.shields.io/badge/NumPy-2.5.5-013243.svg)](./requirements.txt)
[![API Routes](https://img.shields.io/badge/OpenAPI-52%20routes-0F6A5F.svg)](./postman/24base.postman_collection.json)

</div>

<br />

<div align="center">
  <a href="./assets/24base-demo.mp4">
    <img src="./assets/24base-demo.gif" alt="24base 25s Launch Video — Click to watch full 1080p MP4 with audio" width="100%" />
  </a>
  <br />
  <sub><a href="./assets/24base-demo.mp4"><strong>▶ Watch full HD launch video (1080p, with audio)</strong></a></sub>
</div>

---

## Overview

**24base** is a cloud-native, versioned in-memory vector and data engine for read-heavy datasets. It replaces slow disk JSON scans and bloated Python objects with contiguous binary storage (`float32`, `int8`, `1-bit`), O(1) inverted metadata indexing, hybrid read-only SQL (`MemSQL`), SHA-256 verified snapshots, and multi-replica read failover—all served through FastAPI with an offline 3D console.

It targets backend engineers and systems evaluators who need predictable sub-millisecond reads, strict RAM budgets, and consistent recovery after restarts without paid external APIs or heavy cloud lock-in.

**What makes 24base different:**
- **Self-tuning index selection:** `POST /24base/autotune` benchmarks all 7 index engines against your exact `memory_limit_kb` and `min_recall_pct` targets, then switches your library to the fastest qualifying winner.
- **Smaller in RAM than disk:** Contiguous `int8` SQ8 shrinks vectors **14.01×** versus SQLite JSON at `99.33%` Recall@10; packed `1-bit` Hamming hits **64.78×** compression at `10,000 × 128D`.
- **Zero-tear atomic swaps:** Copy-on-write background builds stage new data and indices off-lock, then flip pointers atomically under ordered locks—verified across **35,415 concurrent reads with 0 torn reads**.
- **Built-in crash & tamper safety:** Immutable SHA-256 snapshots (`DATA_DIR/versions/v{N}.json`) reject corrupted reloads (`HTTP 409`), skip damaged files on boot, and auto-load the latest valid version on startup.

---

## Show, Don't Just Tell

### Before vs. After

| Problem | Without 24base | With 24base |
| --- | --- | --- |
| **Disk query latency** (`10k × 128D`) | SQLite parses JSON text: **481.2 ms** p50 (`2.1 QPS`) | Float32 SIMD: **0.4372 ms** p50 (**1,100.7× faster**, `2,225.3 QPS`) |
| **Naive RAM bloat** (`500 × 32D`) | Python `list[float]`: **578.96 KB** (2.1× *larger* than disk) | INT8 SQ8: **25.39 KB** (**10.87× smaller** than SQLite, `99.25%` recall) |
| **Post-filtered empty results** | Top-k runs before filtering and drops valid matches | `filter_mode="auto"` uses O(1) inverted posting lists with exact fallback |
| **Guessing index parameters** | Manual trial-and-error between speed, RAM, and recall | One `POST /24base/autotune` call measures all 7 engines and picks the winner |
| **Live data reloads** | Readers observe empty or half-rebuilt indices | Copy-on-write build off-lock + atomic pointer swap (**0 torn reads**) |

### Measured Benchmarks vs. SQLite Disk Baseline

Reproducible via `POST /24base/benchmarks/run` or the **Benchmarks** tab (`seed=42`, `k=10`, `numpy-float32-simd` + `numpy-hnsw-graph`):

**`500 × 32D` (40 queries)**

| Engine | Build (ms) | p50 (ms) | QPS | Speedup | Recall@10 | Footprint | vs. SQLite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SQLite Disk Baseline | 46.510 | 5.4168 | 178.4 | 1.0× | 100.0% | 276.00 KB | 1.00× |
| Python-Linear | 0.071 | 2.5149 | 389.3 | 2.2× | 100.0% | 578.96 KB | 0.48× |
| Float32 SIMD | 0.774 | **0.0218** | **38,055.4** | **248.5×** | **100.0%** | **85.94 KB** | **3.21× smaller** |
| INT8 SQ8 | 0.763 | **0.0458** | **19,972.0** | **118.3×** | **99.25%** | **25.39 KB** | **10.87× smaller** |
| 1-Bit Hamming | 0.680 | **0.0405** | **23,882.0** | **133.7×** | 31.5% | **9.77 KB** | **28.25× smaller** |
| KD-Tree | 1.549 | 2.2584 | 439.0 | 2.4× | 100.0% | 613.34 KB | 0.45× |
| LSH (`8×8`) | 15.883 | **0.0618** | **15,159.6** | **87.7×** | **90.25%** | 211.50 KB | **1.30× smaller** |
| HNSW (`numpy-hnsw-graph`) | 238.547 | **0.5042** | **1,982.8** | **10.7×** | **100.0%** | 247.53 KB | **1.12× smaller** |
| Query Cache | 0.000 | **0.0001** | **6,557,389.7** | **54,168.0×** | **100.0%** | 51.25 KB | **5.39× smaller** |

**`10,000 × 128D` (15 queries)**

| Engine | Build (ms) | p50 (ms) | QPS | Speedup | Recall@10 | Footprint | vs. SQLite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SQLite Disk Baseline | 697.947 | 481.2163 | 2.1 | 1.0× | 100.0% | 20,244.00 KB | 1.00× |
| Python-Linear | 1.525 | 342.7479 | 2.9 | 1.4× | 100.0% | 37,813.33 KB | 0.54× |
| Float32 SIMD | 87.701 | **0.4372** | **2,225.3** | **1,100.7×** | **100.0%** | **5,468.75 KB** | **3.70× smaller** |
| INT8 SQ8 | 73.944 | **2.2624** | **437.0** | **212.7×** | **99.33%** | **1,445.31 KB** | **14.01× smaller** |
| 1-Bit Hamming | 80.437 | **1.4567** | **684.8** | **330.3×** | 14.67% | **312.50 KB** | **64.78× smaller** |
| KD-Tree | 109.493 | 228.9040 | 4.2 | 2.1× | 100.0% | 38,515.69 KB | 0.53× |
| LSH (`8×8`) | 72.170 | **0.9966** | **981.1** | **482.9×** | 63.33% | 6,253.88 KB | **3.24× smaller** |
| HNSW (`numpy-hnsw-graph`) | 12,541.693 | **1.9699** | **487.6** | **244.3×** | **91.33%** | 8,707.97 KB | **2.32× smaller** |
| Query Cache | 0.000 | **0.0008** | **1,327,440.6** | **601,520.4×** | **100.0%** | 19.22 KB | — |

---

## Quick Start

### Prerequisites
- Python **3.11+** (local venv uses Python 3.12; [`Dockerfile`](./Dockerfile) uses `python:3.11-slim`)
- Optional: Docker & Docker Compose for multi-container cluster runs

### Install & Run

```powershell
# 1. Create virtualenv and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt

# 2. Start the API and offline 3D console
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the interactive 3D console, `/docs` for Swagger UI, and `/health` for node diagnostics.

### Minimal Working Example

```bash
# Seed demo libraries, indices, and replicas
curl -X POST http://127.0.0.1:8000/24base/demo/seed \
  -H "Content-Type: application/json" \
  -d '{"num_vectors": 240, "dim": 32}'

# Auto-tune: pick the fastest cosine index under 128 KB with >= 98% Recall@10
curl -X POST http://127.0.0.1:8000/24base/autotune \
  -H "Content-Type: application/json" \
  -d '{"memory_limit_kb": 128, "min_recall_pct": 98.0, "metric": "cosine"}'

# Run a hybrid vector + SQL metadata query
curl -X POST http://127.0.0.1:8000/24base/sql \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"SELECT text, category, region, score FROM simd-float32-catalog SIMILAR TO 'cloud dataset shard' WHERE region LIKE 'us-%' AND tier = 'hot' LIMIT 5\"}"
```

### Multi-Process or Multi-Container Cluster

```powershell
# Real OS-process primary + 2 independent replica PIDs
.\.venv\Scripts\python.exe scripts\run_cluster.py --base-port 8000 --replicas 2

# 3-container Docker Compose cluster
docker compose -f docker-compose.cluster.yml up --build
```

---

## Core Features & Architecture Highlights

### 1. Self-Tuning Auto-Tuner & 7 Vector Engines
[`app/services/autotuner_service.py`](./app/services/autotuner_service.py) tests `linear`, `vectorized`, `quantized_int8`, `binary_hamming`, `lsh`, `kdtree`, and `hnsw` live against metric compatibility, RAM budget, and Recall@k floor (`apply_to_library: true` swaps a target library immediately). HNSW in [`app/vector_index/hnsw.py`](./app/vector_index/hnsw.py) uses native `hnswlib` when installed and falls back transparently to a deterministic multi-layer NumPy graph (`numpy-hnsw-graph`).

### 2. Versioned Atomic Swaps, Tamper Proof & Startup Autoload
[`app/services/version_manager.py`](./app/services/version_manager.py), [`app/repositories/memory.py`](./app/repositories/memory.py), and [`app/services/index_service.py`](./app/services/index_service.py) build new snapshots and indices off-lock via copy-on-write, then rebind live pointers atomically under ordered write locks (`_swap_epoch`). Snapshots carry canonical SHA-256 checksums (`HTTP 409` on mismatch), use collision-safe filenames in [`app/services/snapshot_service.py`](./app/services/snapshot_service.py) (microseconds + monotonic sequence + UUID6), and auto-load the latest valid version on startup (`BASE24_AUTOLOAD_VERSION=true`).

### 3. Hybrid `MemSQL`, Inverted Posting Lists & 3-Tier Memory Spill
[`app/vector_index/inverted.py`](./app/vector_index/inverted.py) indexes metadata incrementally for `eq`, `ne`, `in`, `prefix`, `contains`, and range predicates; [`app/services/query_sql.py`](./app/services/query_sql.py) layers safe read-only SQL (`SIMILAR TO`, `WHERE`, `GROUP BY`, `COUNT(*)`) over the same locked snapshot. Under RAM pressure, [`app/services/memory_manager.py`](./app/services/memory_manager.py) reclaims memory in three tiers: query cache flush → cold index eviction → binary `.f32` cold-vector disk spill with transparent fault-in on read (`lru`, `lfu`, or strict `HTTP 507`).

### 4. Offline 3D Studio Console, Auth & Developer Parity
[`app/web/`](./app/web/) ships a zero-CDN 3D studio (`mem3d.js`: `Stack`, `Compress`, `Vectors` 3D PCA, `Cluster` click-to-failover, `Crash` recovery) plus 6 engineering tabs (`Live Race` SSE, `Search Lab`, `Memory`, `Recovery`, `Cluster`, `Benchmarks`). When `BASE24_API_KEY` is set, [`app/core/security.py`](./app/core/security.py) enforces `X-API-Key` or `Authorization: Bearer` (`401`/`403`) across 29/53 destructive, admin, restore, write, embedding, and autotune routes—supported in [`sdk/client.py`](./sdk/client.py) and [`postman/24base.postman_collection.json`](./postman/24base.postman_collection.json) (52/52 OpenAPI parity).

> **Naming note:** Internal route prefixes (`/24base/*`), environment variables (`BASE24_API_KEY`, `BASE24_AUTOLOAD_VERSION`), and existing filenames retain their original identifiers for compatibility with tests, SDK, and Postman imports.

---

## Project Layout, Scripts & License

```text
app/
  api/routers/        # /libraries, /admin, /embeddings, /24base
  core/               # config, constants, exceptions, locks, security
  domain/             # entities & Pydantic DTOs
  repositories/       # in-memory store with COW snapshot & atomic swap
  services/           # autotuner, benchmarks, cluster, index, memory, sql, versions
  vector_index/       # vectorized, quantized, lsh, kdtree, hnsw, inverted, linear
  web/                # zero-CDN 3D engine (mem3d.js) & 7-tab console
  tests/              # unit, API, concurrency & regression suites
postman/              # Postman v2.1 collection (52/52 route parity)
scripts/              # run_cluster.py multi-PID launcher
sdk/                  # VectorDBClient Python SDK
```

### Key Commands (`Makefile` & Direct)

| Task | Command |
| --- | --- |
| Run dev server | `uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload` |
| Lint | `ruff check .` (or `make lint`) |
| Type check | `mypy app --ignore-missing-imports` (or `make typecheck`) |
| Run tests | `pytest app\tests -q` (or `make test`) |
| Multi-PID cluster | `python scripts/run_cluster.py --base-port 8000 --replicas 2` |
| Docker cluster | `docker compose -f docker-compose.cluster.yml up --build` |

### Contributing
1. Create a feature branch and keep changes scoped to the relevant module.
2. Add or update tests in [`app/tests/`](./app/tests/) for any behavior change.
3. Run `ruff check .`, `mypy app --ignore-missing-imports`, and `pytest app\tests -q` before opening a pull request.
4. See [`DEMO_GUIDE.md`](./DEMO_GUIDE.md) and [`DESIGN.md`](./DESIGN.md) for walkthrough and UI conventions.

### License
No `LICENSE` file is currently present in this repository. Add an explicit license file before public distribution.
