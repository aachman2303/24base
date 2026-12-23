# MemCloud — Product Brief (PS-10)

- **Product:** MemCloud — Cloud-Native In-Memory Vector & Data Engine
- **Challenge:** NEXATHON 2026 Grand Finale · PS-10 (Hard / Software)
- **Users:** Hackathon judges evaluating systems depth, latency/throughput/memory tradeoffs, consistency after reload/restart, and distributed read scalability; backend engineers integrating via REST or Python SDK.
- **Core Job:** Demonstrate a working in-memory data engine that beats a persisted SQLite disk baseline on both **latency/QPS** and **compact memory footprint**, with verifiable crash recovery, tiered eviction, hybrid SQL+vector queries, and multi-node read failover.
- **Key Constraints:** Must run offline locally on a laptop projector screen with zero external paid APIs or build step; all metrics must be measured live from real executions (never fabricated).
- **Primary Demo Surfaces:** `Overview`, `Live Race` (SSE), `Query Lab` (+ `MemSQL`), `Memory & Eviction`, `Versions & Recovery`, `Replica Cluster`, `Benchmarks`.
