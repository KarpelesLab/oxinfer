#!/usr/bin/env python3
"""Compare prebuilt parity_bench binaries on one machine. Writes one JSON object per run."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def measure(binary, args, device):
    cmd = [binary, str(args.model), f"text={args.text}", f"device={device}",
           f"threads={args.threads}", f"pp={args.pp}", f"tg={args.tg}",
           f"reps={args.reps}", "lookup=0", "draft=none", "gpu_exact=1"]
    # wait4 gives the peak of this process alone. RUSAGE_CHILDREN would keep
    # the highest previous peak, making comparisons depend on run order.
    with tempfile.TemporaryFile() as output:
        with subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        output.seek(0)
        log = output.read().decode(errors="replace")
    if proc.returncode:
        raise SystemExit(f"{cmd} exited with {proc.returncode}\n{log}")
    info = re.search(r"\) on (.+) with (\d+) threads\]", log)
    if not info or info[1].split()[0] != device or int(info[2]) != args.threads:
        raise SystemExit(f"Unexpected backend or thread count for {cmd}\n{log}")
    rates = {}
    for name, n, got, rate in re.findall(
            r"^(pp|tg)(\d+) \((\d+) tok\): best \S+ median ([\d.]+) ", log, re.M):
        if n != got:
            raise SystemExit(f"Expected {name}{n}, measured {got} tokens\n{log}")
        rates[name + n] = float(rate)
    expected = {"pp" + n for n in args.pp.split(",")} | {f"tg{args.tg}"}
    if rates.keys() != expected or min(rates.values()) <= 0:
        raise SystemExit(f"Missing or invalid rates for {cmd}\n{log}")
    mib = usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    return dict(backend=info[1], median_tok_s=rates, peak_rss_mib=round(mib, 1), command=cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--text", type=Path, default=Path(__file__).with_name("corpus.txt"))
    parser.add_argument("--devices", default="cpu,cuda")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--pp", default="128,512")
    parser.add_argument("--tg", type=int, default=32)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if sys.platform not in ("linux", "darwin"):
        parser.error("peak RSS measurement needs Linux or macOS")
    if min(args.tg, args.reps, args.rounds, args.threads) <= 0 or not re.fullmatch(
            r"[1-9]\d*(,[1-9]\d*)*", args.pp):
        parser.error("use positive token counts, repetitions, rounds and threads")
    binaries = {}
    for spec in args.binary:
        label, sep, path = spec.partition("=")
        if not sep or not label or label in binaries or not Path(path).is_file():
            parser.error(f"expected a unique LABEL=PATH to parity_bench, got {spec}")
        binaries[label] = str(Path(path).resolve())
    for device in args.devices.split(","):
        for i in range(args.rounds):
            # Reverse order on alternate rounds to reduce bias from drift.
            for label in (reversed(binaries) if i % 2 else binaries):
                result = measure(binaries[label], args, device)
                print(json.dumps(dict(label=label, round=i+1, **result)), flush=True)


if __name__ == "__main__":
    main()
