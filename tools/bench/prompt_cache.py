#!/usr/bin/env python3
"""Measure full CLI latency for disabled, empty and warm disk prompt caches.

Run under tools/bench/with-lock.sh. The model must already be local. Each timed call
starts a new process. A separate warm-up loads the weights and compiles GPU kernels.
"""

import argparse
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import time

from bench import RE_OUT, RE_TIMES

RESTORE = re.compile(r"\((\d+) restored from the prompt cache in ([\d.]+)s\)")


def measure(command, mode, directory):
    args = command + (["--prompt-cache", "none"] if mode == "disabled" else [])
    start = time.perf_counter()
    run = subprocess.run(args, capture_output=True, env={**os.environ, "OXINFER_PROMPT_CACHE": directory})
    elapsed = time.perf_counter() - start
    log = run.stderr.decode(errors="replace")
    timing, tokens, restore = RE_TIMES.search(log), RE_OUT.search(log), RESTORE.search(log)
    if run.returncode or not timing or not tokens:
        raise SystemExit(f"Could not read the {mode} run\n{log[-2000:]}")
    restored = int(restore[1]) if restore else 0
    if (mode == "warm") != (restored > 0):
        raise SystemExit(f"Unexpected reuse in the {mode} run\n{log[-2000:]}")
    return elapsed, int(timing[1]), restored, tokens[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oxinfer", default="target/release/oxinfer")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    prompt = Path(__file__).with_name("corpus.txt").read_text(encoding="utf-8")[:3600]
    command = [
        args.oxinfer, "--offline", "--model", args.model, "--device", args.device,
        "--threads", str(args.threads), "--max-tokens", "4", "--temp", "0",
        "--show-tokens", "--raw", "-p", prompt,
    ]
    times = {"disabled": [], "cold": [], "warm": []}
    with TemporaryDirectory() as root:
        _, count, _, expected = measure(command, "disabled", root)
        for rep in range(args.reps):
            # Alternate the baseline before and after the pair to limit drift.
            order = ("cold", "warm", "disabled") if rep % 2 else ("disabled", "cold", "warm")
            with TemporaryDirectory(dir=root) as directory:
                for mode in order:
                    elapsed, fed, restored, tokens = measure(command, mode, directory)
                    if fed + restored != count or tokens != expected:
                        raise SystemExit(f"{mode} changed the prompt length or greedy output IDs ({tokens} vs {expected})")
                    times[mode].append(elapsed)
                    size = sum(p.stat().st_size for p in Path(directory).glob("*.oxsnap"))
                    if mode == "cold" and not size:
                        raise SystemExit("No snapshot written. Check model support and the cache directory.")
                    print(f"{mode:8} {elapsed:.3f}s   restored {restored}/{count}   {size / 1e6:.1f} MB on disk", flush=True)
    print("Median wall time   " + "   ".join(f"{mode} {median(v):.3f}s" for mode, v in times.items()))


if __name__ == "__main__":
    main()
