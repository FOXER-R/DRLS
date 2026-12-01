"""Run the formal experiments as one queue of batches, with a speed calibration around each.

    python -I tools/formal_run.py --ils-work ASCII_DIR [--only NAME,...] [--list]

Run from the drdp folder. Every batch writes under results/formal/. For each batch:
  1. calibration run (frozen solver, bcsstk17, seed 1, 10 s; steps per 10 s recorded),
  2. the batch itself (one process, or two arms at the same time for the ablation pairs),
  3. a second calibration run, and a count of sleep / time-change events in the System log
     between the batch start and end (a sleeping machine invalidates the timings).
One JSON line per batch goes to results/formal/schedule_log.jsonl and a marker file to
results/formal/_done/<batch>. A batch with a marker is skipped, and the underlying runners
skip the runs they already have, so the whole queue can simply be started again after an
interruption.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the drdp folder
# Release: instances under <repo>/instances (see instances/README.md); override with
# DRLS_INSTANCES. Solver, Java and the ILS jar can be set with DRLS_SOLVER, DRLS_JAVA
# and DRLS_ILS_JAR. The experiment logic is the one used for the paper.
EXT = os.environ.get("DRLS_INSTANCES", os.path.join(ROOT, "instances"))
OUT = os.path.join(ROOT, "results", "formal")
SOLVER = os.environ.get("DRLS_SOLVER", os.path.join(ROOT, "build", "drdp_ls" + (".exe" if os.name == "nt" else "")))
CALIB_GRAPH = os.path.join(EXT, "clean", "Big", "bcsstk17.mtx")
JAVA = os.environ.get("DRLS_JAVA") or shutil.which("java") or "java"
JAR = os.environ.get("DRLS_ILS_JAR", os.path.join(EXT, "DROMDP.jar"))
PY = [sys.executable, "-I"]

HB = os.path.join(EXT, "clean", "HB")
BIG = os.path.join(EXT, "clean", "Big")
CLEAN = os.path.join(EXT, "clean")
SNAP = os.path.join(EXT, "snap")
SYN = os.path.join(EXT, "synth")
with open(os.path.join(ROOT, "results", "hard_subset.txt"), encoding="utf-8") as _fh:
    HARD = _fh.read().strip()

ABLATIONS = {  # name -> extra solver flags
    "full": "",
    "full_repeat": "",  # A/A control: same seeds as "full", differences are timing noise only
    "no_redundant": "--no-redundant",
    "binary_score": "--binary-score",
    "no_reductions": "--no-reduce --no-twins --no-dominance",
    "no_weights": "--no-weights",
    "no_cc": "--no-cc",
    "no_absorb": "--no-absorb",
}
PAIRS = [("full", "no_redundant"), ("binary_score", "no_reductions"),
         ("no_weights", "no_cc"), ("no_absorb", "full_repeat")]


def ls_cmd(out: str, inst: str, seeds: str, args: str, pattern: str = "*.mtx") -> list[str]:
    return PY + [os.path.join(HERE, "run_experiments.py"), "--solver", SOLVER, "--instances", inst,
                 "--pattern", pattern, "--seeds", seeds, "--out", os.path.join(OUT, out),
                 f"--solver-args={args}"]


def batches(ils_work: str) -> list[dict]:
    b = [
        # Step 1: head-to-head with ILS on its own instances
        {"name": "ls_HB", "arms": [[ls_cmd("ls_HB", HB, "1-20", "--time 10 --trace auto")]]},
        {"name": "ls_Big", "arms": [[ls_cmd("ls_Big", BIG, "1-20", "--time 60 --trace auto")]]},
        {"name": "ils_HB", "arms": [[PY + [os.path.join(HERE, "run_ils_jar.py"), "--java", JAVA, "--jar", JAR,
                                           "--instances", HB, "--work", os.path.join(ils_work, "HB"),
                                           "--out", os.path.join(OUT, "ils_HB.jsonl"), "--jobs", "1",
                                           "--timeout", "14400", "--xmx", "2g"]]]},
        {"name": "ils_Big", "arms": [[PY + [os.path.join(HERE, "run_ils_jar.py"), "--java", JAVA, "--jar", JAR,
                                            "--instances", BIG, "--work", os.path.join(ils_work, "Big"),
                                            "--out", os.path.join(OUT, "ils_Big.jsonl"), "--jobs", "1",
                                            "--timeout", "3600", "--xmx", "2g"]]]},
        # Step 2: scalability
        {"name": "ls_snap", "arms": [[ls_cmd("ls_snap", SNAP, "1-10", "--time 300 --trace auto")]]},
        {"name": "ls_syn", "arms": [[ls_cmd("ls_syn", SYN, "1-10", "--time 300 --trace auto", "*_100000.mtx")]]},
    ]
    # Step 3: ablations, two variants at a time (both arms see the same load)
    for a, c in PAIRS:
        b.append({"name": f"abl_hard_{a}__{c}", "arms": [
            [ls_cmd(f"abl_hard_{v}", CLEAN, "1-10", f"--time 10 --trace auto {ABLATIONS[v]}".strip(), HARD)]
            for v in (a, c)]})
    for a, c in PAIRS:
        b.append({"name": f"abl_large_{a}__{c}", "arms": [
            [ls_cmd(f"abl_large_{v}", SNAP, "1-5", f"--time 60 --trace auto {ABLATIONS[v]}".strip()),
             ls_cmd(f"abl_large_{v}", SYN, "1-5", f"--time 60 --trace auto {ABLATIONS[v]}".strip(), "*_100000.mtx")]
            for v in (a, c)]})
    # Step 4: exact solver (HiGHS) on the same machine
    ilp = PY + [os.path.join(HERE, "ilp_batch.py")]
    b += [
        {"name": "ilp_Big", "arms": [[ilp + ["--instances", BIG, "--out", os.path.join(OUT, "ilp_Big.jsonl"),
                                             "--time-limit", "1200", "--jobs", "1"]]]},
        {"name": "ilp_syn", "arms": [[ilp + ["--instances", SYN, "--pattern", "*_100000.mtx", "--out",
                                             os.path.join(OUT, "ilp_syn.jsonl"), "--time-limit", "1800", "--jobs", "1"]]]},
        {"name": "ilp_snap", "arms": [[ilp + ["--instances", SNAP, "--out", os.path.join(OUT, "ilp_snap.jsonl"),
                                              "--time-limit", "1800", "--jobs", "1"]]]},
    ]
    return b


def calibrate() -> dict:
    p = subprocess.run([SOLVER, CALIB_GRAPH, "--seed", "1", "--time", "10"], capture_output=True, text=True)
    try:
        r = json.loads([l for l in p.stdout.splitlines() if l.strip()][-1])
        return {"steps": r["steps"], "weight": r["weight"], "time_s": r["time_s"]}
    except Exception as e:  # noqa: BLE001 - recorded, the queue goes on
        return {"error": f"{type(e).__name__}: {e}", "stderr": p.stderr[-300:]}


def power_events(start: dt.datetime, end: dt.datetime) -> dict:
    # Kernel-Power 42: entering sleep; Power-Troubleshooter 1: resumed from sleep;
    # Kernel-General 1: system time changed (also logged after the host suspends the VM).
    fmt = "%Y-%m-%dT%H:%M:%S"
    ps = ("$s=[datetime]'%s'; $e=[datetime]'%s'; foreach ($q in @(@('Microsoft-Windows-Kernel-Power',42),"
          "@('Microsoft-Windows-Power-Troubleshooter',1),@('Microsoft-Windows-Kernel-General',1))) {"
          "$n=@(Get-WinEvent -FilterHashtable @{LogName='System';ProviderName=$q[0];Id=$q[1];StartTime=$s;EndTime=$e}"
          " -ErrorAction SilentlyContinue).Count; Write-Output ($q[0]+':'+$q[1]+'='+$n) }") % (
              start.strftime(fmt), end.strftime(fmt))
    try:  # Windows only; elsewhere no events are recorded
        p = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    except OSError:
        return {}
    out = {}
    for line in p.stdout.splitlines():
        if "=" in line:
            k, v = line.rsplit("=", 1)
            out[k.strip()] = int(v) if v.strip().isdigit() else v.strip()
    return out


def run_batch(bt: dict, log_dir: str) -> list[list[int]]:
    """Each arm is a list of commands run one after the other; arms run at the same time."""
    procs = []
    codes: list[list[int]] = []
    for i, arm in enumerate(bt["arms"]):
        log = open(os.path.join(log_dir, f"{bt['name']}_arm{i}.log"), "a", encoding="utf-8")
        procs.append((arm, log))
    # start the first command of every arm, then advance each arm as its command finishes
    state = [[0, None] for _ in procs]
    for i, (arm, log) in enumerate(procs):
        codes.append([])
        state[i][1] = subprocess.Popen(arm[0], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    while any(s[1] is not None for s in state):
        time.sleep(2)
        for i, (arm, log) in enumerate(procs):
            p = state[i][1]
            if p is None or p.poll() is None:
                continue
            codes[i].append(p.returncode)
            state[i][0] += 1
            state[i][1] = (subprocess.Popen(arm[state[i][0]], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
                           if state[i][0] < len(arm) else None)
    for _, log in procs:
        log.close()
    return codes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ils-work", required=True, help="ASCII-only working folder for the ILS jar")
    ap.add_argument("--only", default="", help="comma-separated batch names (default: all, in order)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    queue = batches(a.ils_work)
    if a.only:
        keep = set(a.only.split(","))
        queue = [b for b in queue if b["name"] in keep]
    if a.list:
        for b in queue:
            print(b["name"], f"({len(b['arms'])} arm(s))")
        return 0
    for f in (SOLVER, CALIB_GRAPH):  # Java and the ILS jar are needed only by the ils_* batches
        if not os.path.exists(f):
            sys.exit(f"missing {f}")
    done_dir = os.path.join(OUT, "_done")
    log_dir = os.path.join(OUT, "_logs")
    os.makedirs(done_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    sched = os.path.join(OUT, "schedule_log.jsonl")
    for bt in queue:
        if os.path.exists(os.path.join(done_dir, bt["name"])):
            print(f"skip {bt['name']} (done)", flush=True)
            continue
        print(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} start {bt['name']}", flush=True)
        pre = calibrate()
        start = dt.datetime.now()
        codes = run_batch(bt, log_dir)
        end = dt.datetime.now()
        post = calibrate()
        rec = {"batch": bt["name"], "start": start.isoformat(timespec="seconds"),
               "end": end.isoformat(timespec="seconds"), "hours": round((end - start).total_seconds() / 3600, 3),
               "exit_codes": codes, "calib_pre": pre, "calib_post": post,
               "power_events": power_events(start, end), "solver": SOLVER}
        with open(sched, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        with open(os.path.join(done_dir, bt["name"]), "w", encoding="utf-8") as fh:
            fh.write(rec["end"] + "\n")
        print(f"{end:%Y-%m-%d %H:%M:%S} done {bt['name']} in {rec['hours']:.2f} h; calib "
              f"{pre.get('steps')} -> {post.get('steps')}; exit {codes}; power {rec['power_events']}", flush=True)
    print("queue finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
