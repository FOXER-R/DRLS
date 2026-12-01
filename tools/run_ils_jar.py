"""Run the ILS authors' DROMDP.jar on a set of instances, one JVM per instance.

    python -I tools/run_ils_jar.py --java JAVA_EXE --jar DROMDP.jar --instances DIR \
        --work ASCII_DIR --out ils_runs.jsonl [--jobs 4] [--timeout SECONDS] [--xmx 1g]

The jar (unmodified) reads every .mtx file of the folder given as its only argument,
runs 20 ILS executions per instance (seed 2304, fixed in the jar) and prints
"Execution k OF v Time t" for each. Here each instance gets its own working folder
<work>/<name>/ containing inst/<name>.mtx, so the .xlsx file the jar writes there is not
overwritten by other instances; stdout goes to <work>/<name>/stdout.log and is parsed.

The working folder must have an ASCII-only path: java.exe receives its arguments in the
ANSI code page, so non-ASCII characters (e.g. a Chinese folder name) break the paths.

Instances are run smallest first (by file size). Instances with a complete record in the
output file are skipped, so the batch can be resumed. With --timeout, a JVM is killed
after that many seconds and the executions finished so far are kept (complete=false,
timed_out=true); such an instance also counts as done on resume.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

LINE = re.compile(r"Execution\s+(\d+)\s+OF\s+(-?\d+)\s+Time\s+([0-9.Ee+-]+)")


def parse(stdout: str) -> list[dict]:
    return [{"exec": int(k), "of": int(v), "time_s": float(t)} for k, v, t in LINE.findall(stdout)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--java", required=True)
    ap.add_argument("--jar", required=True)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--xmx", default="1g")
    a = ap.parse_args()
    if not a.work.isascii():
        sys.exit("--work must be an ASCII-only path (see the module docstring)")

    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                # A run stopped by --timeout is a final result under that cap, so it is not
                # repeated on resume either.
                if r.get("complete") or r.get("timed_out"):
                    done.add(r["instance"])
    files = sorted((f for f in os.listdir(a.instances) if f.endswith(".mtx")),
                   key=lambda f: os.path.getsize(os.path.join(a.instances, f)))
    todo = [f for f in files if f not in done]
    os.makedirs(a.work, exist_ok=True)
    jar = os.path.join(a.work, "DROMDP.jar")
    if not os.path.exists(jar):
        shutil.copy2(a.jar, jar)
    print(f"{len(files)} instances, {len(todo)} to run, {a.jobs} in parallel", flush=True)

    lock = threading.Lock()

    def one(name: str) -> dict:
        wd = os.path.join(a.work, os.path.splitext(name)[0])
        shutil.rmtree(wd, ignore_errors=True)
        os.makedirs(os.path.join(wd, "inst"))
        shutil.copy2(os.path.join(a.instances, name), os.path.join(wd, "inst", name))
        cmd = [a.java, f"-Xmx{a.xmx}", "-jar", os.path.join("..", "DROMDP.jar"), "inst"]
        t0 = time.perf_counter()
        timed_out = False
        with open(os.path.join(wd, "stdout.log"), "w", encoding="utf-8") as log:
            p = subprocess.Popen(cmd, cwd=wd, stdout=log, stderr=subprocess.STDOUT)
            try:
                p.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                timed_out = True
        with open(os.path.join(wd, "stdout.log"), encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        runs = parse(text)
        rec = {"instance": name, "runs": runs, "complete": len(runs) == 20 and not timed_out,
               "timed_out": timed_out, "exit_code": p.returncode,
               "wall_s": round(time.perf_counter() - t0, 3), "cmd": cmd, "jobs": a.jobs}
        if not runs:
            rec["stdout_tail"] = text[-1500:]
        return rec

    with ThreadPoolExecutor(max_workers=a.jobs) as pool, open(a.out, "a", encoding="utf-8") as out:
        futures = {pool.submit(one, f): f for f in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with lock:
                out.write(json.dumps(rec) + "\n")
                out.flush()
            ofs = [r["of"] for r in rec["runs"]]
            summary = f"best={min(ofs)} mean={sum(ofs) / len(ofs):.2f}" if ofs else "NO RESULTS"
            print(f"[{k}/{len(todo)}] {rec['instance']}: {len(ofs)} runs, {summary}, "
                  f"wall {rec['wall_s']:.0f}s{' TIMEOUT' if rec['timed_out'] else ''}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
