"""Seeded synthetic graphs for scalability tests, written as MatrixMarket pattern symmetric.

    python -I tools/gen_graphs.py OUTDIR [--seed 1] [--sizes 100000,1000000]

Families (n = number of vertices):
  ba_m1_<n>   Barabasi-Albert, 1 edge per new vertex (a tree: many leaves)
  ba_m3_<n>   Barabasi-Albert, 3 edges per new vertex
  cl_<n>      Chung-Lu with power-law expected degrees (exponent 2.5, mean ~5): heavy tail,
              many degree-1 vertices and some isolated ones
  rgg_<n>     random geometric graph in the unit square, mean degree ~8
  grid_<n>    sqrt(n) x sqrt(n) grid (4-neighbour)
  trimesh_<n> triangulated grid (one diagonal per cell, degree <= 6), like 2D finite-element meshes
  fem3_<n>    finite-element-like: an s x s grid of mesh nodes with 3 vertices (degrees of freedom)
              per node; the 3 vertices of a node form a clique and are joined to all vertices of
              the 8 neighbouring nodes, so each node's vertices are closed twins (as in bcsstk*)
Every file is regenerated identically from (family, n, seed).
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np


def ba(n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    # Preferential attachment via the repeated-endpoints list; starts from a star on m+1 vertices.
    targets = list(range(1, m + 1))
    edges = [(0, t) for t in targets]
    rep = [0] * m + targets
    for v in range(m + 1, n):
        chosen: set[int] = set()
        while len(chosen) < m:
            chosen.add(rep[int(rng.integers(len(rep)))])
        for t in chosen:
            edges.append((v, t))
            rep += [v, t]
    return np.array(edges, dtype=np.int64)


def chung_lu(n: int, rng: np.random.Generator, gamma: float = 2.5, mean: float = 5.0) -> np.ndarray:
    i = np.arange(1, n + 1, dtype=np.float64)
    w = i ** (-1.0 / (gamma - 1.0))
    w *= mean * n / w.sum()
    m = int(round(w.sum() / 2))
    p = w / w.sum()
    u = rng.choice(n, size=m, p=p)
    v = rng.choice(n, size=m, p=p)
    return np.stack([u, v], axis=1)


def rgg(n: int, rng: np.random.Generator, mean_deg: float = 8.0) -> np.ndarray:
    r = math.sqrt(mean_deg / (math.pi * n))
    pts = rng.random((n, 2))
    cells = max(1, int(1.0 / r))
    cx = np.minimum((pts[:, 0] * cells).astype(np.int64), cells - 1)
    cy = np.minimum((pts[:, 1] * cells).astype(np.int64), cells - 1)
    order = np.lexsort((cy, cx))
    key = cx[order] * cells + cy[order]
    starts = np.searchsorted(key, np.arange(cells * cells))
    ends = np.searchsorted(key, np.arange(cells * cells), side="right")
    out = []
    for a in range(cells):
        for b in range(cells):
            c = a * cells + b
            mine = order[starts[c]:ends[c]]
            if len(mine) == 0:
                continue
            for da, db in ((0, 0), (0, 1), (1, -1), (1, 0), (1, 1)):
                a2, b2 = a + da, b + db
                if not (0 <= a2 < cells and 0 <= b2 < cells):
                    continue
                other = order[starts[a2 * cells + b2]:ends[a2 * cells + b2]]
                if len(other) == 0:
                    continue
                d = pts[mine][:, None, :] - pts[other][None, :, :]
                close = (d ** 2).sum(axis=2) <= r * r
                ii, jj = np.nonzero(close)
                uu, vv = mine[ii], other[jj]
                keep = uu < vv if (da, db) == (0, 0) else np.ones(len(uu), dtype=bool)
                out.append(np.stack([uu[keep], vv[keep]], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 2), dtype=np.int64)


def grid(n: int) -> tuple[int, np.ndarray]:
    s = int(round(math.sqrt(n)))
    idx = np.arange(s * s).reshape(s, s)
    h = np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1)
    v = np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], axis=1)
    return s * s, np.concatenate([h, v])


def trimesh(n: int, rng: np.random.Generator) -> tuple[int, np.ndarray]:
    # Grid with one random diagonal per cell (so the mesh is not perfectly regular).
    s = int(round(math.sqrt(n)))
    idx = np.arange(s * s).reshape(s, s)
    h = np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1)
    v = np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], axis=1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    flip = rng.random(len(a)) < 0.5
    diag = np.where(flip[:, None], np.stack([a, d], axis=1), np.stack([b, c], axis=1))
    return s * s, np.concatenate([h, v, diag])


def fem3(n: int) -> tuple[int, np.ndarray]:
    s = max(2, int(round(math.sqrt(n / 3))))
    node = np.arange(s * s).reshape(s, s)
    pairs = []
    for di, dj in ((0, 1), (1, -1), (1, 0), (1, 1)):
        # node (i, j) joined to node (i + di, j + dj), for every i, j where both exist
        a = node[max(0, -di):s - max(0, di), max(0, -dj):s - max(0, dj)]
        b = node[max(0, -di) + di:s - max(0, di) + di, max(0, -dj) + dj:s - max(0, dj) + dj]
        pairs.append(np.stack([a.ravel(), b.ravel()], axis=1))
    node_edges = np.concatenate(pairs)
    k = 3
    out = []
    for p in range(k):  # clique inside each node
        for q in range(p + 1, k):
            out.append(np.stack([np.arange(s * s) * k + p, np.arange(s * s) * k + q], axis=1))
    for p in range(k):  # complete bipartite between neighbouring nodes
        for q in range(k):
            out.append(np.stack([node_edges[:, 0] * k + p, node_edges[:, 1] * k + q], axis=1))
    return s * s * k, np.concatenate(out)


def write_mtx(path: str, n: int, edges: np.ndarray, comment: str) -> int:
    e = edges[edges[:, 0] != edges[:, 1]]
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("%%MatrixMarket matrix coordinate pattern symmetric\n")
        fh.write(f"% {comment}\n")
        fh.write(f"{n} {n} {len(e)}\n")
        # lower triangle, 1-based (row > col)
        np.savetxt(fh, e[:, ::-1] + 1, fmt="%d")
    return len(e)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sizes", default="100000,1000000")
    ap.add_argument("--families", default="ba_m1,ba_m3,cl,rgg,grid")
    ap.add_argument("--suffix", default="", help="appended to file names, e.g. _train")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for n in [int(x) for x in a.sizes.split(",")]:
        for fam in a.families.split(","):
            rng = np.random.default_rng([a.seed, n, sum(map(ord, fam))])
            if fam == "ba_m1":
                nn, e = n, ba(n, 1, rng)
            elif fam == "ba_m3":
                nn, e = n, ba(n, 3, rng)
            elif fam == "cl":
                nn, e = n, chung_lu(n, rng)
            elif fam == "rgg":
                nn, e = n, rgg(n, rng)
            elif fam == "grid":
                nn, e = grid(n)
            elif fam == "trimesh":
                nn, e = trimesh(n, rng)
            elif fam == "fem3":
                nn, e = fem3(n)
            else:
                raise SystemExit(f"unknown family {fam}")
            path = os.path.join(a.outdir, f"{fam}_{n}{a.suffix}.mtx")
            m = write_mtx(path, nn, e, f"generated by drdp/tools/gen_graphs.py family={fam} n={n} seed={a.seed}")
            print(f"{path}: n={nn} m={m}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
