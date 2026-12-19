#!/usr/bin/env python3
"""Exclusive CPU benchmark lock so Stage 2 A/B benchmarks never contend with the background farm.

Usage:
  python3 scripts/bench_lock.py <cmd> [args...]

While the lock is held:
  - exclusive flock on /tmp/agy-bench.lock
  - marker file /tmp/agy-bench.active (watched by santa farm.py to pause launching new chunks)
  - sets VW_CPU=1 in child env by default (unless already set)
"""
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

LOCK_PATH = Path("/tmp/agy-bench.lock")
ACTIVE_PATH = Path("/tmp/agy-bench.active")


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: bench_lock.py <cmd> [args...]", file=sys.stderr)
        return 2

    cmd = sys.argv[1:]
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        ACTIVE_PATH.write_text(f"{os.getpid()} {int(time.time())} {' '.join(cmd)}\n")
        try:
            env = dict(os.environ)
            env.setdefault("VW_CPU", "1")
            proc = subprocess.run(cmd, env=env)
            return proc.returncode
        finally:
            try:
                ACTIVE_PATH.unlink()
            except FileNotFoundError:
                pass
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())
