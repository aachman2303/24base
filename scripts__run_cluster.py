#!/usr/bin/env python3
"""Launch a genuine multi-process MemCloud cluster (1 primary + 2 independent read replicas).

Each node runs as its own OS process (separate PID, port, Python GIL, and RAM)
sharing immutable SHA-256 verified version snapshots in DATA_DIR/versions/.

Usage:
    python scripts/run_cluster.py
    python scripts/run_cluster.py --base-port 8000 --replicas 2 --data-dir ./data_cluster
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def wait_healthy(url: str, timeout: float = 15.0) -> dict | None:
    deadline = time.time() + timeout
    with httpx.Client(timeout=1.5) as client:
        while time.time() < deadline:
            try:
                r = client.get(f"{url}/health")
                if r.status_code == 200:
                    return r.json()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.25)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real multi-process MemCloud cluster")
    parser.add_argument("--base-port", type=int, default=8000)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data_cluster"))
    parser.add_argument("--verify-only", action="store_true", help="Seed, sync, probe, verify, then exit")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    python_exe = sys.executable
    procs: list[tuple[str, str, subprocess.Popen]] = []

    replica_urls = [f"http://127.0.0.1:{args.base_port + i}" for i in range(1, args.replicas + 1)]
    primary_url = f"http://127.0.0.1:{args.base_port}"

    def spawn(node_id: str, role: str, port: int, extra_env: dict[str, str]) -> None:
        env = {
            **os.environ,
            "DATA_DIR": str(data_dir),
            "MEMCLOUD_NODE_ID": node_id,
            "MEMCLOUD_ROLE": role,
            "PYTHONPATH": str(PROJECT_ROOT),
            **extra_env,
        }
        cmd = [
            python_exe,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        p = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env)
        procs.append((node_id, f"http://127.0.0.1:{port}", p))

    try:
        spawn("primary", "primary", args.base_port, {"REPLICA_URLS": ",".join(replica_urls)})
        for i in range(1, args.replicas + 1):
            spawn(f"replica-{i}", "replica", args.base_port + i, {})

        print(f"Starting MemCloud cluster (1 primary + {args.replicas} replicas)...")
        for nid, url, _ in procs:
            info = wait_healthy(url)
            if not info:
                raise RuntimeError(f"Node {nid} failed healthcheck at {url}")
            print(f"  [UP] {nid:10s} url={url} pid={info['pid']} role={info['role']} backend={info['simd_backend']}")

        # Seed demo dataset on primary & commit immutable version v1
        api_key = (os.getenv("MEMCLOUD_API_KEY") or "").strip()
        auth_headers = {"X-API-Key": api_key} if api_key else {}
        with httpx.Client(timeout=30.0, headers=auth_headers) as client:
            seed = client.post(f"{primary_url}/memcloud/demo/seed", json={"num_vectors": 180, "dim": 32})
            seed.raise_for_status()
            ver = seed.json().get("version", {}).get("version") or seed.json().get("current_version", 1)
            print(f"\nPrimary committed immutable version v{ver}")

            # Trigger independent replica processes to atomically reload v{ver} from shared snapshot store
            for nid, url, _ in procs[1:]:
                r = client.post(f"{url}/memcloud/versions/{ver}/reload")
                r.raise_for_status()
                ni = client.get(f"{url}/memcloud/node-info").json()
                print(
                    f"  [SYNCED] {nid:10s} pid={ni['pid']} version=v{ni['current_version']} "
                    f"chunks={ni['chunks']} reload_ms={r.json()['reload_time_ms']}"
                )

            # Verify identical top-k search across primary + all independent replica PIDs
            libs = client.get(f"{primary_url}/libraries/").json()
            target_lib = libs[0]["id"]
            emb = client.post(
                f"{primary_url}/memcloud/embed-local",
                json={"text": "cloud dataset shard", "dim": libs[0]["embedding_dim"] or 32},
            ).json()["embedding"]

            ref_ids = None
            for nid, url, _ in procs:
                res = client.post(
                    f"{url}/libraries/{target_lib}/chunks/search",
                    json={"vector": emb, "k": 5, "use_cache": False},
                )
                res.raise_for_status()
                top_ids = [item["chunk_id"] for item in res.json()["results"]]
                if ref_ids is None:
                    ref_ids = top_ids
                match = top_ids == ref_ids
                print(f"  [QUERY]  {nid:10s} top5_match_primary={match}")
                if not match:
                    raise RuntimeError(f"Replica {nid} diverged from primary!")

        print(f"\nCluster ready! Console: {primary_url}/  |  Live probe: {primary_url}/memcloud/cluster/live-probe")
        if args.verify_only:
            print("VERIFY_ONLY_PASS: All independent OS processes verified consistent.")
            return 0

        print("Press Ctrl+C to shut down all cluster processes.")
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down cluster...")
        return 0
    finally:
        for nid, _, p in procs:
            if p.poll() is None:
                if os.name == "nt":
                    p.terminate()
                else:
                    p.send_signal(signal.SIGTERM)
        for _, _, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    raise SystemExit(main())
