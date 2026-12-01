"""Independent Python implementation of graph reading and DRDF checking.

Written separately from the C++ code (src/graph.cpp, src/drdf.cpp) so the two can
audit each other. Graph semantics must match the C++ reader:
  * undirected simple graph; self-loops dropped; repeated entries merged;
  * MatrixMarket ("%%MatrixMarket ... coordinate") and DIMACS ("p" line) ids are 1-based;
  * otherwise a plain edge list, ids remapped to 0..n-1 in increasing id order.

Only the standard library and numpy are used.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Graph:
    n: int
    us: np.ndarray  # int64, us[k] < vs[k], each undirected edge once
    vs: np.ndarray
    stats: dict = field(default_factory=dict)
    raw_us: np.ndarray | None = None  # entries as read (0-based, loops removed, not deduplicated)
    raw_vs: np.ndarray | None = None

    @property
    def m(self) -> int:
        return int(self.us.size)

    def neighbours(self) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in range(self.n)]
        for u, v in zip(self.us.tolist(), self.vs.tolist()):
            adj[u].append(v)
            adj[v].append(u)
        return adj

    def multiplicities(self) -> list[dict[int, int]]:
        """How often each neighbour occurs in the raw adjacency lists, as a reader that
        does not merge duplicates (e.g. the ILS Java code) would see it."""
        mult: list[dict[int, int]] = [dict() for _ in range(self.n)]
        for u, v in zip(self.raw_us.tolist(), self.raw_vs.tolist()):
            mult[u][v] = mult[u].get(v, 0) + 1
            mult[v][u] = mult[v].get(u, 0) + 1
        return mult


def _data_lines(text: str):
    for lineno, line in enumerate(text.splitlines(), 1):
        yield lineno, line.strip()


def _ints(tokens, k, path, lineno):
    try:
        return [int(t) for t in tokens[:k]]
    except ValueError as exc:
        raise ValueError(f"{path}:{lineno}: expected {k} integers") from exc


def read_graph(path: str) -> Graph:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    kind = "edgelist"
    for i, (_, line) in enumerate(_data_lines(text)):
        if i == 0 and line.lower().startswith("%%matrixmarket"):
            kind = "mtx"
            break
        if not line or line[0] in "c#%":
            continue
        if line[0] == "p":
            kind = "dimacs"
        break

    pairs: list[tuple[int, int]] = []
    if kind == "mtx":
        lines = _data_lines(text)
        _, header = next(lines)
        if "coordinate" not in header.lower():
            raise ValueError(f"{path}: only coordinate MatrixMarket is supported")
        size = None
        for lineno, line in lines:
            if not line or line.startswith("%"):
                continue
            if size is None:
                rows, cols, nnz = _ints(line.replace(",", " ").split(), 3, path, lineno)
                # Same convention as the C++ reader: one shared vertex range of size max(rows, cols).
                size = (max(rows, cols), nnz)
                continue
            if len(pairs) == size[1]:
                break
            i, j = _ints(line.replace(",", " ").split(), 2, path, lineno)
            if not (1 <= i <= rows and 1 <= j <= cols):
                raise ValueError(f"{path}:{lineno}: index out of range")
            pairs.append((i - 1, j - 1))
        if size is None or len(pairs) < size[1]:
            raise ValueError(f"{path}: truncated MatrixMarket file")
        n = size[0]
    elif kind == "dimacs":
        n = None
        for lineno, line in _data_lines(text):
            if not line or line[0] in "c#%":
                continue
            tok = line.replace(",", " ").split()
            if tok[0] == "p":
                n = int(tok[2])
            elif tok[0] in ("e", "a"):
                if n is None:
                    raise ValueError(f"{path}:{lineno}: edge before 'p' line")
                u, v = _ints(tok[1:], 2, path, lineno)
                if not (1 <= u <= n and 1 <= v <= n):
                    raise ValueError(f"{path}:{lineno}: vertex out of range")
                pairs.append((u - 1, v - 1))
            else:
                raise ValueError(f"{path}:{lineno}: unexpected DIMACS line")
        if n is None:
            raise ValueError(f"{path}: missing 'p' line")
    else:
        raw = []
        for lineno, line in _data_lines(text):
            if not line or line[0] in "#%":
                continue
            raw.append(tuple(_ints(line.replace(",", " ").split(), 2, path, lineno)))
        ids = sorted({x for e in raw for x in e})
        index = {x: k for k, x in enumerate(ids)}
        pairs = [(index[a], index[b]) for a, b in raw]
        n = len(ids)

    arr = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    loops = arr[:, 0] == arr[:, 1]
    arr = arr[~loops]
    raw_us, raw_vs = arr[:, 0].copy(), arr[:, 1].copy()
    lo = np.minimum(arr[:, 0], arr[:, 1])
    hi = np.maximum(arr[:, 0], arr[:, 1])
    uniq = np.unique(np.stack([lo, hi], axis=1), axis=0) if arr.size else arr
    stats = {
        "raw_entries": len(pairs),
        "self_loops": int(loops.sum()),
        "duplicates": int(arr.shape[0] - uniq.shape[0]),
    }
    return Graph(n, uniq[:, 0].copy(), uniq[:, 1].copy(), stats, raw_us, raw_vs)


def read_labeling(path: str) -> np.ndarray:
    tokens: list[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s[0] in "c#":
                continue
            tokens.extend(s.split())
    if not tokens:
        raise ValueError(f"{path}: empty labeling file")
    n = int(tokens[0])
    values = tokens[1:]
    if len(values) != n:
        raise ValueError(f"{path}: header says {n} values, found {len(values)}")
    return np.array([int(x) for x in values], dtype=np.int64)


def write_labeling(path: str, f, comment: str = "") -> None:
    f = [int(x) for x in f]
    with open(path, "w", encoding="utf-8") as fh:
        if comment:
            fh.write(f"c {comment}\n")
        fh.write(f"{len(f)}\n")
        for k in range(0, len(f), 40):
            fh.write(" ".join(map(str, f[k:k + 40])) + "\n")


def check(g: Graph, f) -> dict:
    """Checks the DRDF definition with vectorised neighbour counts."""
    f = np.asarray(f, dtype=np.int64)
    if f.shape != (g.n,):
        return {"feasible": False, "error": f"labeling has {f.size} values, graph has {g.n} vertices"}
    if f.size and (f.min() < 0 or f.max() > 3):
        return {"feasible": False, "error": "values must be in {0,1,2,3}"}
    two = (f == 2).astype(np.int64)
    three = (f == 3).astype(np.int64)
    n2 = np.bincount(g.us, weights=two[g.vs], minlength=g.n) + np.bincount(g.vs, weights=two[g.us], minlength=g.n)
    n3 = np.bincount(g.us, weights=three[g.vs], minlength=g.n) + np.bincount(g.vs, weights=three[g.us], minlength=g.n)
    ok = (f >= 2) | ((f == 1) & (n2 + n3 >= 1)) | ((f == 0) & ((n3 >= 1) | (n2 >= 2)))
    bad = np.flatnonzero(~ok)
    return {
        "feasible": bad.size == 0,
        "weight": int(f.sum()),
        "violations": int(bad.size),
        "examples_1based": (bad[:10] + 1).tolist(),
    }


def instance_name(path: str) -> str:
    return os.path.basename(path)
