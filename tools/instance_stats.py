"""Structural statistics of a set of instances, as CSV.

    python -I tools/instance_stats.py <dir> [--pattern "*.mtx"] [--csv out.csv]

Columns: n, m (distinct undirected edges), max/avg degree, isolated vertices, the
MatrixMarket symmetry keyword, raw entries, self-loops, duplicate entries, and
`dup_pairs`: vertex pairs listed more than once (ignoring direction). A reader that does
not merge duplicates sees those neighbours twice.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drdp_lib  # noqa: E402


def mm_symmetry(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as fh:
        first = fh.readline().lower().split()
    return first[-1] if first and first[0].startswith("%%matrixmarket") else ""


def stats(path: str) -> dict:
    g = drdp_lib.read_graph(path)
    deg = np.bincount(g.us, minlength=g.n) + np.bincount(g.vs, minlength=g.n)
    lo = np.minimum(g.raw_us, g.raw_vs)
    hi = np.maximum(g.raw_us, g.raw_vs)
    _, counts = np.unique(np.stack([lo, hi], axis=1), axis=0, return_counts=True) if lo.size else (None, np.array([]))
    return {
        "instance": os.path.basename(path), "n": g.n, "m": g.m,
        "max_deg": int(deg.max()) if g.n else 0, "avg_deg": round(float(deg.mean()), 3) if g.n else 0,
        "isolated": int((deg == 0).sum()), "symmetry": mm_symmetry(path),
        "raw_entries": g.stats["raw_entries"], "self_loops": g.stats["self_loops"],
        "duplicates": g.stats["duplicates"], "dup_pairs": int((counts > 1).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--pattern", default="*.mtx")
    ap.add_argument("--csv")
    a = ap.parse_args()
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(a.dir) for f in fs if fnmatch.fnmatch(f, a.pattern))
    rows = []
    for p in files:
        try:
            rows.append(stats(p))
        except ValueError as exc:  # e.g. a dense "array" file, which is not a graph
            rows.append({"instance": os.path.basename(p), "error": str(exc).split(": ", 1)[-1]})
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    rows = [{c: r.get(c, "") for c in cols} for r in rows]
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(",".join(str(r[c]) for c in cols))
    return 0


if __name__ == "__main__":
    sys.exit(main())
