# MemCloud (PS-10) — 2-Minute Judge Pitch & Demo Guide

## 1. Opening Hook (15 seconds)
> "Read-heavy cloud datasets waste time re-reading and parsing JSON from disk on every request. **MemCloud** is our cloud-native in-memory data engine that stores vectors in compact **IEEE-754 float32** matrices (**smaller in RAM than JSON on disk**), accelerates queries with **SIMD BLAS + O(1) inverted metadata indexing**, enforces **two-tier memory budgets with cold disk spill**, guarantees **consistent reads across SHA-256 verified restarts**, and scales out across **real independent replica processes**."

## 2. Live 5-Step Demo Flow (75 seconds)
1. **Load Demo Dataset** (top bar) → Seeds 4 synthetic datasets (`Float32 SIMD`, `LSH`, `KD-Tree`, `Linear`), builds inverted posting-list indices, commits `v1` with SHA-256, and syncs 3 read replicas.
2. **Benchmarks → Run Live Benchmark** → Show the **6-row ablation ladder**:
   - *SQLite Disk Baseline* → *Python Linear* → ***Float32 SIMD*** (dramatically faster AND **smaller RAM footprint than SQLite JSON on disk!**) → *KD-Tree* → *LSH* → *Query Cache* (~1 µs repeat reads).
3. **Query Lab** → Run a hybrid search using a **metadata predicate** (`prefix` / `in` / `contains`) on `simd-float32-catalog`. Point out `inverted_pre_simd`, `posting_lists_touched`, and `numpy-float32-simd` in the **Query Execution Plan**. Re-run to hit the **version-keyed query cache**.
4. **Memory & Eviction** → Click **Spill Cold Vectors to Disk** to show true **two-tier memory management** (`.f32` cold spill freeing RAM with zero data loss — next query faults vectors transparently back in).
5. **Versions & Recovery** → Click **Run Crash + Recovery** → watches RAM drop to `0 chunks`, reloads `v1`, verifies SHA-256, and proves **exact top-k ID match**.
6. **Replica Cluster** → Stop `replica-1`, send a **20-Read Burst** (zero downtime failover), then restart `replica-1` to watch catch-up. *(Bonus: mention `python scripts/run_cluster.py` or `docker-compose.cluster.yml` for independent OS-process / container replicas!)*

## 3. Tough Judge Q&A (30 seconds)
- **"Does your in-memory engine waste RAM?"** → *No.* Switching from Python `list[float]` (~28 B/float) to contiguous `float32` (**4 B/float**) shrinks vector payloads **~7×**—smaller than SQLite JSON text on disk—plus cold vectors spill to `.f32` files when budgets fill.
- **"Are your replicas actually distributed?"** → Yes, we provide both an in-process simulator (safe 1-click UI failover demo) **and** a real multi-process launcher (`scripts/run_cluster.py`) + `docker-compose.cluster.yml` where every node has its own OS PID, port, GIL, and memory, sharing immutable SHA-256 verified versions.
- **"How do you prevent stale or corrupt reads on reload?"** → Atomic `tmp → fsync → os.replace` writes, canonical SHA-256 tamper detection (`HTTP 409`), dirty-index auto-rebuild on mutations, and version-keyed cache invalidation.
- **"What are the limitations?"** → Pure-Python `KD-Tree`/`LSH` remain in the repo as educational comparisons; production scale (10M+ vectors) would add HNSW graph indexing and object-store (S3/GCS) snapshot replication.
