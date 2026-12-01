"""Exact DRDP solvers: an ILP (solved with HiGHS through scipy) and brute force.

ILP (values {0,2,3}; y_v = [f(v)=2], z_v = [f(v)=3]):
    min  sum 2 y_v + 3 z_v
    s.t. y_v + z_v <= 1
         2 y_v + 2 z_v + sum_{u in N(v)} (y_u + 2 z_u) >= 2        for every v
With --allow-one, x_v = [f(v)=1] is added with cost 1, to y_v+z_v+x_v <= 1 and with
coefficient 1 to the covering row of v. Check of the covering row:
    f(v)=0: sum y_u + 2 sum z_u >= 2  <=> a 3-neighbour or two 2-neighbours;
    f(v)=1: sum y_u + 2 sum z_u >= 1  <=> a neighbour with value >= 2;
    f(v)>=2: row holds trivially.
These rows follow from the definition; compare them with the formulations of
Cai et al. (arXiv:1902.07863) before citing them in the paper.

--ils-semantics replaces the coefficient of y_u by min(mult(v,u), 2), where mult counts
how often u appears in v's raw adjacency list. That reproduces how a reader that does
not merge duplicate entries (the ILS Java code) judges feasibility.

Usage:
    python -I tools/exact.py ilp <graph> [--time-limit S] [--allow-one] [--ils-semantics] [--out FILE] [--write-lp FILE]
    python -I tools/exact.py brute <graph> [--allow-one] [--ils-semantics]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drdp_lib  # noqa: E402


def _y_coefficients(g: drdp_lib.Graph, ils_semantics: bool) -> list[dict[int, int]]:
    if ils_semantics:
        return [{u: min(c, 2) for u, c in d.items()} for d in g.multiplicities()]
    return [{u: 1 for u in nb} for nb in g.neighbours()]


def solve_ilp(g: drdp_lib.Graph, time_limit: float | None = None, allow_one: bool = False,
              ils_semantics: bool = False, verbose: bool = False) -> dict:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    n = g.n
    nvar = 3 * n if allow_one else 2 * n
    ycoef = _y_coefficients(g, ils_semantics)
    rows, cols, vals = [], [], []
    for v in range(n):  # covering rows 0..n-1
        rows += [v, v]
        cols += [v, n + v]
        vals += [2, 2]
        if allow_one:
            rows.append(v); cols.append(2 * n + v); vals.append(1)
        for u, c in ycoef[v].items():
            rows += [v, v]
            cols += [u, n + u]
            vals += [c, 2]
    for v in range(n):  # one value per vertex, rows n..2n-1
        rows += [n + v, n + v]
        cols += [v, n + v]
        vals += [1, 1]
        if allow_one:
            rows.append(n + v); cols.append(2 * n + v); vals.append(1)
    A = coo_matrix((vals, (rows, cols)), shape=(2 * n, nvar)).tocsr()
    lb = np.concatenate([np.full(n, 2.0), np.full(n, -np.inf)])
    ub = np.concatenate([np.full(n, np.inf), np.full(n, 1.0)])
    c = np.concatenate([np.full(n, 2.0), np.full(n, 3.0)] + ([np.full(n, 1.0)] if allow_one else []))
    options = {"disp": verbose, "mip_rel_gap": 0.0}
    if time_limit:
        options["time_limit"] = float(time_limit)
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=np.ones(nvar),
               bounds=Bounds(0, 1), options=options)
    elapsed = time.perf_counter() - t0
    out = {"status": int(res.status), "message": res.message, "time_s": elapsed,
           "optimal": res.status == 0}
    if res.x is not None:
        x = np.round(res.x).astype(np.int64)
        f = 2 * x[:n] + 3 * x[n:2 * n] + (x[2 * n:] if allow_one else 0)
        out["labeling"] = f
        out["objective"] = int(f.sum())
    bound = getattr(res, "mip_dual_bound", None)
    if bound is not None and np.isfinite(bound):
        out["lower_bound"] = int(np.ceil(bound - 1e-6))
    return out


def write_lp(g: drdp_lib.Graph, path: str, allow_one: bool = False, ils_semantics: bool = False) -> None:
    """CPLEX LP file of the same model, e.g. for `gurobi_cl ResultFile=... model.lp`."""
    ycoef = _y_coefficients(g, ils_semantics)
    with open(path, "w", encoding="utf-8") as fh:
        terms = [f"2 y{v} + 3 z{v}" + (f" + x{v}" if allow_one else "") for v in range(g.n)]
        fh.write("Minimize\n obj: " + " + ".join(terms) + "\nSubject To\n")
        for v in range(g.n):
            parts = [f"2 y{v}", f"2 z{v}"] + ([f"x{v}"] if allow_one else [])
            for u, c in sorted(ycoef[v].items()):
                parts += [f"{c} y{u}", f"2 z{u}"]
            fh.write(f" cov{v}: " + " + ".join(parts) + " >= 2\n")
            fh.write(f" one{v}: y{v} + z{v}" + (f" + x{v}" if allow_one else "") + " <= 1\n")
        fh.write("Binary\n")
        names = [f"y{v} z{v}" + (f" x{v}" if allow_one else "") for v in range(g.n)]
        for k in range(0, len(names), 20):
            fh.write(" " + " ".join(names[k:k + 20]) + "\n")
        fh.write("End\n")


def brute_force(g: drdp_lib.Graph, allow_one: bool = False, ils_semantics: bool = False,
                max_n: int = 18, fixed: dict[int, int] | None = None,
                domains: dict[int, list[int]] | None = None) -> dict:
    """Depth-first enumeration with weight pruning; each vertex's condition is checked
    as soon as its whole closed neighbourhood has a value. For tiny graphs only.
    `fixed` maps vertices to forced values and `domains` to lists of allowed values
    (both used to test reduction rules; `fixed` wins where both are given)."""
    n = g.n
    if n > max_n:
        raise ValueError(f"brute force limited to n <= {max_n}")
    domain = [0, 1, 2, 3] if allow_one else [0, 2, 3]
    fixed = dict(fixed or {})
    for v, vals in (domains or {}).items():
        if v not in fixed:
            fixed[v] = list(vals)
    ycoef = _y_coefficients(g, ils_semantics)
    nb = g.neighbours()
    ready: list[list[int]] = [[] for _ in range(n)]  # vertices checkable once vertex i is set
    for v in range(n):
        ready[max([v] + nb[v])].append(v)
    f = [0] * n
    best = [3 * n + 1, None]

    def ok(v: int) -> bool:
        if f[v] >= 2:
            return True
        if any(f[u] == 3 for u in nb[v]):
            return True
        twos = sum(ycoef[v][u] for u in nb[v] if f[u] == 2)
        return twos >= (2 if f[v] == 0 else 1)

    def rec(i: int, w: int) -> None:
        if w >= best[0]:
            return
        if i == n:
            best[0], best[1] = w, list(f)
            return
        choice = fixed.get(i, domain)
        for val in (choice if isinstance(choice, list) else [choice]):
            f[i] = val
            if all(ok(v) for v in ready[i]):
                rec(i + 1, w + val)
        f[i] = 0

    rec(0, 0)
    return {"objective": best[0], "labeling": np.array(best[1], dtype=np.int64), "optimal": True}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=["ilp", "brute"])
    ap.add_argument("graph")
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--allow-one", action="store_true")
    ap.add_argument("--ils-semantics", action="store_true")
    ap.add_argument("--out", help="write the labeling found")
    ap.add_argument("--write-lp", help="also write the model as a CPLEX LP file")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    g = drdp_lib.read_graph(a.graph)
    if a.write_lp:
        write_lp(g, a.write_lp, a.allow_one, a.ils_semantics)
    if a.method == "ilp":
        r = solve_ilp(g, a.time_limit, a.allow_one, a.ils_semantics, a.verbose)
    else:
        r = brute_force(g, a.allow_one, a.ils_semantics)
    report = {"instance": drdp_lib.instance_name(a.graph), "n": g.n, "m": g.m, "method": a.method,
              "allow_one": a.allow_one, "ils_semantics": a.ils_semantics}
    report.update({k: v for k, v in r.items() if k != "labeling"})
    if "labeling" in r:
        chk = drdp_lib.check(g, r["labeling"])  # judged on the simple graph, whatever the model
        report["simple_graph_feasible"] = chk["feasible"]
        if a.out:
            drdp_lib.write_labeling(a.out, r["labeling"], f"instance={report['instance']} method={a.method}")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
