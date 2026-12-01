"""LP-relaxation lower bound for DRDP (independent of the MIP solve in exact.py).

    python -I tools/lp_bound.py GRAPH [GRAPH ...]

Same model as exact.py (values {0,2,3}; y_v = [f(v)=2], z_v = [f(v)=3]) with 0 <= y, z <= 1
continuous, solved by scipy.optimize.linprog (HiGHS). Any DRDF satisfies the constraints, so
ceil(LP optimum) is a valid lower bound on the DRDP optimum of the simple graph.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drdp_lib  # noqa: E402


def lp_bound(g: drdp_lib.Graph) -> float:
    n = g.n
    nb = g.neighbours()
    rows, cols, vals = [], [], []
    for v in range(n):  # covering: 2y_v + 2z_v + sum_{u in N(v)} (y_u + 2 z_u) >= 2
        rows += [v, v]
        cols += [v, n + v]
        vals += [2, 2]
        for u in nb[v]:
            rows += [v, v]
            cols += [u, n + u]
            vals += [1, 2]
    for v in range(n):  # y_v + z_v <= 1
        rows += [n + v, n + v]
        cols += [v, n + v]
        vals += [1, 1]
    A = coo_matrix((vals, (rows, cols)), shape=(2 * n, 2 * n)).tocsr()
    # linprog uses A_ub x <= b_ub: negate the covering rows
    sign = np.concatenate([-np.ones(n), np.ones(n)])
    from scipy.sparse import diags
    A_ub = diags(sign) @ A
    b_ub = np.concatenate([-2 * np.ones(n), np.ones(n)])
    c = np.concatenate([2 * np.ones(n), 3 * np.ones(n)])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, 1), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(res.fun)


def main() -> int:
    for path in sys.argv[1:]:
        g = drdp_lib.read_graph(path)
        val = lp_bound(g)
        print(f"{drdp_lib.instance_name(path)}: n={g.n} m={g.m} LP={val:.3f} lower bound={math.ceil(val - 1e-6)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
