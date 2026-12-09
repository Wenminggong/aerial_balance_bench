"""CLI for manifest preparation, physical collection and offline data audit."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from .protocol import GROUPS, ROOT, prepare, read_prepared
from .archive import verified


@contextmanager
def collection_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root/".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    for cmd in ("smoke", "collect"):
        parser = sub.add_parser(cmd)
        parser.add_argument("--headless", action="store_true")
        parser.add_argument("--device", default="cuda:0")
        if cmd == "collect":
            parser.add_argument("--group", choices=GROUPS)
    sub.add_parser("audit")
    args = cli.parse_args()
    with collection_lock(ROOT):
        if args.command == "prepare":
            prepare(ROOT)
            print(ROOT / "prepared/episodes.csv")
            return
        m, _ = read_prepared(ROOT)
        if args.command == "audit":
            from .report import audit
            audit(ROOT, m)
            return
        if args.command == "smoke":
            groups = ["smoke"]
        else:
            verified(ROOT/"smoke", m)
            groups = [args.group] if args.group else GROUPS
        logs = ROOT/"console"
        logs.mkdir(exist_ok=True)
        for group in groups:
            path = ROOT/group
            if not path.exists():
                log = logs/f"{group}-{time.time_ns()}.log"
                print(f"Starting {group}: {log}", flush=True)
                with log.open("w") as stream:
                    result = subprocess.run([sys.executable, "-u", "-m", __package__+".worker", str(ROOT),
                                             group, args.device, str(int(args.headless))],
                                            stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode or not (path/"complete.json").is_file():
                    raise RuntimeError(f"Kit exit={result.returncode}, publication={path.exists()}; see {log}")
            receipt = verified(path, m)
            print(f"Verified {group}: {receipt['num_envs']} slots, {receipt['elapsed_s']:.1f}s", flush=True)

if __name__ == "__main__":
    main()
