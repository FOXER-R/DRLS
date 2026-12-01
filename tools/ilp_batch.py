"""Run tools/exact.py ilp on many instances in parallel; one JSON line per instance.

    python -I tools/ilp_batch.py --instances DIR --out results/ilp_big.jsonl
        [--pattern "*.mtx"] [--time-limit 1800] [--jobs 3] [--skip a.mtx,b.mtx]

Resumable: instances already in the output file are skipped. The solution found is
written next to the output (<out>_solutions/<instance>.sol) and re-checked by exact.py
on the simple graph (field simple_graph_feasible).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pattern", default="*.mtx", help="comma-separated file name patterns")
    ap.add_argument("--time-limit", type=float, default=1800.0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--skip", default="", help="comma-separated instance file names to leave out")
    a = ap.parse_args()

    pats = [p.strip() for p in a.pattern.split(",") if p.strip()]
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    files = []
    for root, _, names in os.walk(a.instances):
        for nm in sorted(names):
            if any(fnmatch.fnmatch(nm, p) for p in pats) and nm not in skip:
                files.append(os.path.join(root, nm))
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done.add(json.loads(line)["instance"])
    todo = [f for f in files if os.path.basename(f) not in done]
    sol_dir = os.path.splitext(a.out)[0] + "_solutions"
    os.makedirs(sol_dir, exist_ok=True)
    print(f"{len(files)} instances, {len(todo)} to run, {a.jobs} in parallel, "
          f"time limit {a.time_limit:g}s", flush=True)

    def run(path: str) -> dict:
        name = os.path.basename(path)
        cmd = [sys.executable, "-I", os.path.join(HERE, "exact.py"), "ilp", path,
               "--time-limit", str(a.time_limit), "--out", os.path.join(sol_dir, name + ".sol")]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        wall = time.perf_counter() - t0
        rec = {"instance": name, "exit_code": p.returncode, "wall_s": round(wall, 2)}
        lines = [ln for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
        if lines:
            rec.update(json.loads(lines[-1]))
            rec["instance"] = name
        else:
            rec["stderr_tail"] = p.stderr[-2000:]
        return rec

    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex, open(a.out, "a", encoding="utf-8") as out:
        futs = {ex.submit(run, f): f for f in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"[{k}/{len(todo)}] {rec['instance']}: obj={rec.get('objective')} "
                  f"lb={rec.get('lower_bound')} optimal={rec.get('optimal')} "
                  f"feasible={rec.get('simple_graph_feasible')} wall={rec['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
