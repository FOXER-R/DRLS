"""Compare the values ILS reports with exact results on the same instances.

    python -I tools/compare_with_ils.py --instances DIR --ils-runs execs_Table_7.csv \
        --ils-table Table_7.csv --out results.csv [--time-limit 60] [--jobs 6]

For every instance, solves the ILP twice (scipy/HiGHS, with a time limit):
  * simple: the DRDF definition on the simple graph (duplicate matrix entries merged);
  * ils:    neighbours counted as often as they appear in the raw entries, i.e. the
            feasibility test of the ILS Java reader.
Then records ILS's best and mean over its 20 runs (execs_Table_7.csv) and ACO's best
(Table_7.csv, values copied by the ILS authors), and flags `ils_below_lb` when ILS's
best is strictly below the simple-graph lower bound: such a value cannot belong to a
double Roman dominating function of the graph.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def norm(name: str) -> str:
    """Instance names differ between sheets (e.g. 'bp_____0' vs 'bp_0.mtx')."""
    base = name[:-4] if name.endswith(".mtx") else name
    return "".join(ch for ch in base.lower() if ch != "_")


def load_ils_runs(path: str) -> dict[str, list[float]]:
    runs = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 3 or not row[1] or row[1] == "Instance":
                continue
            vals = [float(row[k]) for k in range(2, len(row), 2) if row[k] not in ("", "-")]
            if vals:
                runs[norm(row[1])] = vals
    return runs


def load_aco(path: str) -> dict[str, float | None]:
    """Column 'ACO 20' OF from Table_7.csv (best of 20 ACO runs as reported)."""
    aco = {}
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header = next(i for i, r in enumerate(rows) if len(r) > 1 and r[1] == "Instance")
    groups = rows[header - 1]
    col = next(i for i, g in enumerate(groups) if g.strip() == "ACO 20")
    for r in rows[header + 1:]:
        if len(r) > col and r[1]:
            try:
                aco[norm(r[1])] = float(r[col])
            except ValueError:
                aco[norm(r[1])] = None
    return aco


def solve_one(args: tuple[str, float]) -> dict:
    path, tl = args
    import drdp_lib
    import exact
    g = drdp_lib.read_graph(path)
    out = {"instance": os.path.basename(path), "n": g.n, "m": g.m, "duplicates": g.stats["duplicates"]}
    for tag, ils in (("simple", False), ("ils", True)):
        r = exact.solve_ilp(g, time_limit=tl, ils_semantics=ils)
        out[f"{tag}_ub"] = r.get("objective", "")
        out[f"{tag}_lb"] = r.get("lower_bound", r.get("objective", "") if r["optimal"] else "")
        out[f"{tag}_optimal"] = r["optimal"]
        out[f"{tag}_time_s"] = round(r["time_s"], 2)
        if tag == "simple" and "labeling" in r:
            out["simple_ub_checked"] = drdp_lib.check(g, r["labeling"])["feasible"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--ils-runs", required=True)
    ap.add_argument("--ils-table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()

    ils = load_ils_runs(a.ils_runs)
    aco = load_aco(a.ils_table)
    files = sorted(os.path.join(a.instances, f) for f in os.listdir(a.instances) if f.endswith(".mtx"))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        results = list(pool.map(solve_one, [(p, a.time_limit) for p in files]))

    for r in results:
        key = norm(r["instance"])
        runs = ils.get(key)
        r["ils_best"] = min(runs) if runs else ""
        r["ils_mean"] = round(sum(runs) / len(runs), 3) if runs else ""
        r["aco_best"] = aco.get(key, "")
        lb = r["simple_lb"]
        r["ils_below_lb"] = bool(runs) and lb != "" and min(runs) < lb
        r["aco_below_lb"] = r["aco_best"] not in ("", None) and lb != "" and r["aco_best"] < lb
    cols = list(results[0].keys())
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(results)

    flagged = [r for r in results if r["ils_below_lb"]]
    print(f"{len(results)} instances; ILS best below the simple-graph lower bound on {len(flagged)}:")
    for r in flagged:
        print(f"  {r['instance']}: ILS best {r['ils_best']}, simple LB {r['simple_lb']} "
              f"(optimal={r['simple_optimal']}), ILS-semantics optimum {r['ils_ub']}, ACO {r['aco_best']}")
    print(f"ACO below the simple-graph lower bound on {sum(r['aco_below_lb'] for r in results)} instance(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
