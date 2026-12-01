"""Batch runner: every (instance, seed) pair, solutions re-checked independently.

    python -I tools/run_experiments.py --solver build/drdp_greedy.exe --instances DIR \
        --seeds 1-10 --out results/greedy [--pattern "*.mtx,*.col"] [--jobs 4] [--timeout 3600] \
        [--solver-args="--time-limit 100"]

Write --solver-args with '=' as shown; otherwise argparse takes a value that starts
with '--' for an option of its own.

The solver is called as `<solver> <instance> --seed S --out <labeling> <solver-args>` and
must print a JSON object on its last stdout line. Each run is appended to
<out>/runs.jsonl together with the verdict of tools/check_solution.py's checker on the
labeling file, so a reported weight is never trusted on its own. Runs already present
in runs.jsonl are skipped, so an interrupted batch can be resumed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import json
import os
import platform
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drdp_lib  # noqa: E402


def parse_seeds(spec: str) -> list[int]:
    seeds: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def list_instances(path: str, pattern: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    patterns = [p.strip() for p in pattern.split(",") if p.strip()]
    found = []
    for dirpath, _, files in os.walk(path):
        for f in files:
            if any(fnmatch.fnmatch(f, p) for p in patterns):
                found.append(os.path.join(dirpath, f))
    return sorted(found)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", required=True)
    ap.add_argument("--instances", required=True, help="instance file or directory (searched recursively)")
    ap.add_argument("--pattern", default="*.mtx", help="comma-separated file name patterns")
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1, help="parallel runs; keep 1 for timing-sensitive comparisons")
    ap.add_argument("--timeout", type=float, default=None, help="kill a run after this many seconds")
    ap.add_argument("--solver-args", default="", help="extra arguments, as one quoted string")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "solutions"), exist_ok=True)
    runs_path = os.path.join(a.out, "runs.jsonl")
    done = set()
    if os.path.exists(runs_path):
        with open(runs_path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                done.add((r["instance_path"], r["seed"]))

    instances = list_instances(a.instances, a.pattern)
    seeds = parse_seeds(a.seeds)
    extra = shlex.split(a.solver_args)
    meta = {
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "solver": os.path.abspath(a.solver), "solver_args": extra, "seeds": seeds,
        "instances": len(instances), "jobs": a.jobs, "timeout": a.timeout,
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "python": sys.version.split()[0],
    }
    with open(os.path.join(a.out, f"meta_{int(time.time())}.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    todo = [(p, s) for p in instances for s in seeds if (os.path.abspath(p), s) not in done]
    print(f"{len(instances)} instances x {len(seeds)} seeds; {len(todo)} runs to do", flush=True)
    lock = threading.Lock()
    graph_cache: dict[str, drdp_lib.Graph] = {}

    def one(path: str, seed: int) -> dict:
        name = os.path.basename(path)
        sol = os.path.join(a.out, "solutions", f"{name}__s{seed}.sol")
        cmd = [a.solver, path, "--seed", str(seed), "--out", sol] + extra
        rec = {"instance": name, "instance_path": os.path.abspath(path), "seed": seed, "cmd": cmd}
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
            rec["exit_code"] = p.returncode
            lines = [l for l in p.stdout.splitlines() if l.strip()]
            if lines:
                try:
                    rec["solver"] = json.loads(lines[-1])
                except json.JSONDecodeError:
                    rec["solver_stdout_tail"] = lines[-1][:500]
            if p.stderr.strip():
                rec["stderr_tail"] = p.stderr.strip()[-500:]
        except subprocess.TimeoutExpired:
            rec["exit_code"] = None
            rec["timed_out"] = True
        rec["wall_s"] = time.perf_counter() - t0
        if os.path.exists(sol):
            with lock:
                g = graph_cache.get(path)
                if g is None:
                    g = graph_cache[path] = drdp_lib.read_graph(path)
            chk = drdp_lib.check(g, drdp_lib.read_labeling(sol))
            rec["check"] = chk
            reported = rec.get("solver", {}).get("weight")
            rec["weight_matches"] = (reported == chk.get("weight"))
        else:
            rec["check"] = {"feasible": False, "error": "no labeling file"}
        return rec

    bad = 0
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool, open(runs_path, "a", encoding="utf-8") as out:
        futures = {pool.submit(one, p, s): (p, s) for p, s in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            ok = rec["check"].get("feasible") and rec.get("weight_matches")
            bad += not ok
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"[{k}/{len(todo)}] {rec['instance']} seed={rec['seed']} "
                  f"weight={rec['check'].get('weight')} {'ok' if ok else 'PROBLEM'}", flush=True)
    print(f"done; {bad} run(s) infeasible, failed or with mismatching weight")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
