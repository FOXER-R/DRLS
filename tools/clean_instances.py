"""Rewrite instances as clean MatrixMarket graphs: square n x n, "coordinate pattern
symmetric", each undirected edge exactly once (row > column), no self-loops.

    python -I tools/clean_instances.py <in_dir> <out_dir> [--pattern "*.mtx"]

Our readers give the same graph for the original and the cleaned file. A reader that
adds both directions of every listed entry without merging duplicates (the ILS Java
code) also gets the simple graph from the cleaned file, so ILS can be rerun on exactly
the graph the DRDF definition refers to. Files that are not graphs (dense "array"
files) are skipped and reported.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drdp_lib  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--pattern", default="*.mtx")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for name in sorted(os.listdir(a.in_dir)):
        if not fnmatch.fnmatch(name, a.pattern):
            continue
        src = os.path.join(a.in_dir, name)
        try:
            g = drdp_lib.read_graph(src)
        except ValueError as exc:
            print(f"skip {name}: {exc}")
            continue
        with open(os.path.join(a.out_dir, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("%%MatrixMarket matrix coordinate pattern symmetric\n")
            fh.write(f"% cleaned from {name}: self-loops dropped ({g.stats['self_loops']}), "
                     f"duplicate entries merged ({g.stats['duplicates']}), n = max(rows, cols)\n")
            fh.write(f"{g.n} {g.n} {g.m}\n")
            for u, v in zip(g.vs.tolist(), g.us.tolist()):  # v > u: lower triangle
                fh.write(f"{u + 1} {v + 1}\n")
        print(f"{name}: n={g.n} m={g.m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
