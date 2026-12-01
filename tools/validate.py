"""Self-tests for the readers, checkers and exact solvers. Usage:

    python -I tools/validate.py [--cases N] [--build DIR]

If DIR (default ./build) holds drdp_check(.exe) and drdp_greedy(.exe), the C++ tools are
cross-checked against the Python ones as well. Exit code 0 only if every test passes.
"""
from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drdp_lib  # noqa: E402
import exact  # noqa: E402

ROOT = os.path.dirname(HERE)
FIX = os.path.join(ROOT, "tests", "fixtures")
failures: list[str] = []


def expect(cond: bool, msg: str) -> None:
    if not cond:
        failures.append(msg)
        print("FAIL:", msg)


def graph_from_edges(n: int, edges) -> drdp_lib.Graph:
    arr = np.array(sorted({(min(u, v), max(u, v)) for u, v in edges if u != v}), dtype=np.int64).reshape(-1, 2)
    return drdp_lib.Graph(n, arr[:, 0].copy(), arr[:, 1].copy(), {}, arr[:, 0].copy(), arr[:, 1].copy())


def naive_is_drdf(n: int, edges, f) -> bool:
    """Literal transcription of the definition, kept deliberately simple."""
    nb = {v: set() for v in range(n)}
    for u, v in edges:
        if u != v:
            nb[u].add(v)
            nb[v].add(u)
    for v in range(n):
        if f[v] == 0:
            if not (any(f[u] == 3 for u in nb[v]) or sum(1 for u in nb[v] if f[u] == 2) >= 2):
                return False
        elif f[v] == 1:
            if not any(f[u] >= 2 for u in nb[v]):
                return False
    return True


def random_graph(rng: random.Random, n: int, p: float):
    return [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p]


def write_dimacs(path: str, n: int, edges) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"p edge {n} {len(edges)}\n")
        for u, v in edges:
            fh.write(f"e {u + 1} {v + 1}\n")


def test_readers() -> None:
    graphs = [drdp_lib.read_graph(os.path.join(FIX, name)) for name in ("house.mtx", "house.col", "house.edges")]
    ref = sorted(zip(graphs[0].us.tolist(), graphs[0].vs.tolist()))
    expect(ref == [(0, 1), (0, 3), (0, 4), (1, 2), (1, 4), (2, 3)], f"house.mtx edges wrong: {ref}")
    for g in graphs[1:]:
        expect(sorted(zip(g.us.tolist(), g.vs.tolist())) == ref, "house formats disagree")
    expect(graphs[0].stats == {"raw_entries": 8, "self_loops": 1, "duplicates": 1}, f"house.mtx stats {graphs[0].stats}")
    j = drdp_lib.read_graph(os.path.join(FIX, "jgl009.mtx"))
    print(f"jgl009: n={j.n} m={j.m} stats={j.stats}")
    expect(j.stats["raw_entries"] == 50, "jgl009 should have 50 entries")


def test_exact_and_checker(cases: int) -> None:
    rng = random.Random(20261126)
    for case in range(cases):
        n = rng.randint(1, 9)
        edges = random_graph(rng, n, rng.choice([0.15, 0.3, 0.5, 0.8]))
        g = graph_from_edges(n, edges)
        bf023 = exact.brute_force(g)["objective"]
        bf0123 = exact.brute_force(g, allow_one=True)["objective"]
        ilp = exact.solve_ilp(g)
        ilp1 = exact.solve_ilp(g, allow_one=True)
        expect(bf023 == bf0123, f"case {case}: optimum over {{0,2,3}} {bf023} != over {{0,1,2,3}} {bf0123}")
        expect(ilp["optimal"] and ilp["objective"] == bf023, f"case {case}: ILP {ilp.get('objective')} != brute {bf023}")
        expect(ilp1["objective"] == bf023, f"case {case}: ILP with ones {ilp1.get('objective')} != {bf023}")
        expect(drdp_lib.check(g, ilp["labeling"])["feasible"], f"case {case}: ILP labeling infeasible")
        expect(naive_is_drdf(n, edges, ilp["labeling"].tolist()), f"case {case}: naive check rejects ILP labeling")
        for _ in range(20):  # random labelings: vectorised checker vs naive definition
            f = [rng.choice([0, 0, 1, 2, 3]) for _ in range(n)]
            expect(drdp_lib.check(g, f)["feasible"] == naive_is_drdf(n, edges, f), f"case {case}: checkers disagree on {f}")


def test_paths_cycles() -> None:
    """Compare brute force with the closed forms we believe hold (Beeler et al. 2016;
    Ahangar et al. 2017). A mismatch means either the code or our recollection is wrong."""
    for n in range(1, 16):
        g = graph_from_edges(n, [(i, i + 1) for i in range(n - 1)])
        got = exact.brute_force(g)["objective"]
        want = n if n % 3 == 0 else n + 1
        expect(got == want, f"path P{n}: brute force {got}, formula {want}")
    for n in range(3, 16):
        g = graph_from_edges(n, [(i, (i + 1) % n) for i in range(n)])
        got = exact.brute_force(g)["objective"]
        want = n if n % 6 in (0, 2, 3, 4) else n + 1
        expect(got == want, f"cycle C{n}: brute force {got}, formula {want}")


def leaf_rule_fixings(n: int, edges) -> dict[int, int]:
    """Rule R2: a vertex with >= 2 leaf neighbours gets 3 and those leaves get 0."""
    nb = {v: set() for v in range(n)}
    for u, v in edges:
        nb[u].add(v)
        nb[v].add(u)
    fixed: dict[int, int] = {}
    for u in range(n):
        leaves = [x for x in nb[u] if len(nb[x]) == 1]
        if len(leaves) >= 2:
            fixed[u] = 3
            for x in leaves:
                fixed[x] = 0
    return fixed


def test_reduction_rules(cases: int) -> None:
    """Rule R2 must never change the optimum. Graphs are random cores with leaves hung
    on random vertices, so supports with 1, 2 or more leaves all occur. Also checks
    that the rule is not extended to supports with a single leaf, where it can fail."""
    rng = random.Random(99)
    applied = single_leaf_counterexamples = 0
    for case in range(cases):
        core = rng.randint(1, 7)
        edges = random_graph(rng, core, rng.choice([0.2, 0.4, 0.7]))
        n = core
        for _ in range(rng.randint(1, 6)):
            edges.append((rng.randrange(core), n))
            n += 1
        g = graph_from_edges(n, edges)
        opt = exact.brute_force(g)["objective"]
        fixed = leaf_rule_fixings(n, edges)
        if fixed:
            applied += 1
            got = exact.brute_force(g, fixed=fixed)["objective"]
            expect(got == opt, f"rule R2 changed the optimum on case {case}: {got} vs {opt}, edges={edges}")
        nb = g.neighbours()
        for u in range(n):  # the single-leaf variant, for information only
            leaves = [x for x in nb[u] if len(nb[x]) == 1]
            if len(leaves) == 1 and u not in fixed:
                if exact.brute_force(g, fixed={u: 3, leaves[0]: 0})["objective"] != opt:
                    single_leaf_counterexamples += 1
                break
    print(f"rule R2 applied on {applied}/{cases} graphs, optimum unchanged in all; "
          f"single-leaf variant would have failed on {single_leaf_counterexamples} graph(s)")


def neighbour_sets(n: int, edges) -> dict[int, set[int]]:
    nb = {v: set() for v in range(n)}
    for u, v in edges:
        if u != v:
            nb[u].add(v)
            nb[v].add(u)
    return nb


def restrictions(n: int, edges, r2: bool = True, twins: bool = True, dominance: bool = True):
    """Independent transcription of the fixings made before the local search:
    isolated -> 2; rule R2; R3: closed twins (N[u] = N[v]) other than the smallest id of
    their class -> 0; R4: u with N[u] a proper subset of some N[v] -> value in {0, 2}."""
    nb = neighbour_sets(n, edges)
    fixed = {v: 2 for v in range(n) if not nb[v]}
    counts = {"r2_fixed": 0, "twin_zero": 0, "no_three": 0}
    if r2:
        r2_fix = leaf_rule_fixings(n, edges)
        fixed.update(r2_fix)
        counts["r2_fixed"] = len(r2_fix)
    domains: dict[int, list[int]] = {}
    for u in range(n):
        if u in fixed:
            continue
        cu = nb[u] | {u}
        nonrep = strict = False
        for v in nb[u]:
            cv = nb[v] | {v}
            if cu == cv and v < u:
                nonrep = True
            elif cu < cv:
                strict = True
        if twins and nonrep:
            fixed[u] = 0
            counts["twin_zero"] += 1
        elif dominance and strict:
            domains[u] = [0, 2]
            counts["no_three"] += 1
    restrictions.counts = counts  # read by test_ls_reductions
    return fixed, domains


def random_graph_with_twins(rng: random.Random, max_n: int = 12):
    """Random core, then closed twins, vertices dominated by an existing vertex, and leaves."""
    n = rng.randint(1, 6)
    edges = random_graph(rng, n, rng.choice([0.2, 0.4, 0.7]))
    nb = neighbour_sets(n, edges)

    def add(u: int, v: int) -> None:
        edges.append((u, v))
        nb.setdefault(u, set()).add(v)
        nb.setdefault(v, set()).add(u)

    for kind in ("twin", "dominated", "leaf"):
        for _ in range(rng.randint(0, 3)):
            if n >= max_n:
                break
            v, t = rng.randrange(n), n
            n += 1
            nb[t] = set()
            old = list(nb[v])
            add(t, v)
            if kind == "twin":
                for w in old:
                    add(t, w)
            elif kind == "dominated":
                for w in old:
                    if rng.random() < 0.5:
                        add(t, w)
    return n, edges


def test_dominance_rules(cases: int) -> None:
    """Rules R3 (twins) and R4 (dominance), alone and together with R2, must never change
    the optimum (brute force over {0,2,3} with the fixings / restricted domains)."""
    rng = random.Random(2027)
    applied = 0
    wrong_controls = [0, 0]
    for case in range(cases):
        n, edges = random_graph_with_twins(rng)
        g = graph_from_edges(n, edges)
        opt = exact.brute_force(g)["objective"]
        any_rule = False
        for r2, tw, dom in ((True, True, True), (False, True, False), (False, False, True), (True, False, True)):
            fixed, domains = restrictions(n, edges, r2, tw, dom)
            if len(fixed) > sum(1 for v in range(n) if not g.neighbours()[v]) or domains:
                any_rule = True
            got = exact.brute_force(g, fixed=fixed, domains=domains)["objective"]
            expect(got == opt, f"rules r2={r2} twins={tw} dominance={dom} changed the optimum on case {case}: "
                               f"{got} vs {opt}, n={n}, edges={edges}")
        applied += any_rule
        # Negative controls: two plausible but wrong strengthenings. If the test graphs never
        # caught them, the test above would be too weak to mean anything.
        nb = neighbour_sets(n, edges)
        closed = {v: nb[v] | {v} for v in range(n)}
        weak = {u: [0, 2] for u in range(n) if any(closed[u] <= closed[v] for v in nb[u])}
        if weak and exact.brute_force(g, domains=weak)["objective"] != opt:
            wrong_controls[0] += 1
        zero = {u: 0 for u in range(n) if any(closed[u] < closed[v] for v in nb[u])}
        if zero and exact.brute_force(g, fixed=zero)["objective"] != opt:
            wrong_controls[1] += 1
    print(f"twin/dominance rules applied on {applied}/{cases} graphs, optimum unchanged in all; "
          f"wrong variants caught: 'no 3 on any dominated vertex, twins' representatives included' "
          f"on {wrong_controls[0]} graph(s), 'strictly dominated -> 0' on {wrong_controls[1]}")
    expect(wrong_controls[0] > 0 and wrong_controls[1] > 0, "dominance test too weak: wrong variants never caught")


def test_ils_semantics() -> None:
    path = os.path.join(FIX, "jgl009.mtx")
    g = drdp_lib.read_graph(path)
    simple = exact.brute_force(g)
    ils = exact.brute_force(g, ils_semantics=True)
    ilp_ils = exact.solve_ilp(g, ils_semantics=True)
    chk = drdp_lib.check(g, ils["labeling"])
    print(f"jgl009: optimum on the simple graph = {simple['objective']}; optimum when duplicate entries "
          f"count twice (ILS reader) = {ils['objective']} (ILP: {ilp_ils.get('objective')}); "
          f"that labeling is {'feasible' if chk['feasible'] else 'INFEASIBLE'} on the simple graph "
          f"(violations={chk.get('violations')}, labeling={ils['labeling'].tolist()})")
    expect(ilp_ils["objective"] == ils["objective"], "ILS-semantics ILP and brute force disagree on jgl009")


def find_exe(build: str, name: str) -> str | None:
    for cand in (name + ".exe", name):
        p = os.path.join(build, cand)
        if os.path.isfile(p):
            return p
    return None


def test_cpp(build: str, cases: int) -> None:
    check_exe, greedy_exe = find_exe(build, "drdp_check"), find_exe(build, "drdp_greedy")
    if not (check_exe and greedy_exe):
        print(f"(skipping C++ cross-checks: binaries not found in {build})")
        return
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("house.mtx", "house.col", "house.edges", "jgl009.mtx"):
            sol = os.path.join(tmp, "s.txt")
            out = subprocess.run([greedy_exe, os.path.join(FIX, name), "--seed", "3", "--out", sol],
                                 capture_output=True, text=True)
            expect(out.returncode == 0, f"greedy failed on {name}: {out.stderr}")
            g = drdp_lib.read_graph(os.path.join(FIX, name))
            expect(drdp_lib.check(g, drdp_lib.read_labeling(sol))["feasible"], f"greedy infeasible on {name}")
        for case in range(cases):
            n = rng.randint(1, 12)
            edges = random_graph(rng, n, rng.choice([0.1, 0.25, 0.5]))
            gpath, sol = os.path.join(tmp, "g.col"), os.path.join(tmp, "s.txt")
            write_dimacs(gpath, n, edges)
            g = drdp_lib.read_graph(gpath)
            opt = exact.solve_ilp(g)["objective"]
            for seed in (1, 2):
                out = subprocess.run([greedy_exe, gpath, "--seed", str(seed), "--out", sol], capture_output=True, text=True)
                expect(out.returncode == 0, f"greedy case {case}: exit {out.returncode} {out.stderr}")
                chk = drdp_lib.check(g, drdp_lib.read_labeling(sol))
                expect(chk["feasible"] and chk["weight"] >= opt, f"greedy case {case}: {chk} vs opt {opt}")
            for _ in range(10):
                f = [rng.choice([0, 0, 1, 2, 3]) for _ in range(n)]
                drdp_lib.write_labeling(sol, f)
                cpp = subprocess.run([check_exe, gpath, sol], capture_output=True, text=True).returncode
                py = 0 if drdp_lib.check(g, f)["feasible"] else 1
                expect(cpp == py, f"C++ checker {cpp} vs Python {py} on case {case}, f={f}")


def test_ls(build: str, cases: int) -> None:
    """Local search with --verify (internal state rechecked every step): the result must
    be feasible and never below the optimum; also reports how often it reaches it."""
    ls_exe = find_exe(build, "drdp_ls")
    if not ls_exe:
        print(f"(skipping local search tests: drdp_ls not found in {build})")
        return
    rng = random.Random(11)
    hits = total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for case in range(cases):
            n = rng.randint(2, 40)
            edges = random_graph(rng, n, rng.choice([0.05, 0.1, 0.2, 0.4]))
            gpath, sol = os.path.join(tmp, "g.col"), os.path.join(tmp, "s.txt")
            write_dimacs(gpath, n, edges)
            g = drdp_lib.read_graph(gpath)
            opt = exact.solve_ilp(g)["objective"]
            for seed in (1, 2):
                out = subprocess.run([ls_exe, gpath, "--seed", str(seed), "--max-steps", "3000", "--time", "30",
                                      "--verify", "--out", sol], capture_output=True, text=True)
                expect(out.returncode == 0, f"ls case {case}: exit {out.returncode} {out.stderr.strip()}")
                if out.returncode != 0:
                    continue
                chk = drdp_lib.check(g, drdp_lib.read_labeling(sol))
                expect(chk["feasible"] and chk["weight"] >= opt, f"ls case {case}: {chk} vs opt {opt}")
                total += 1
                hits += chk["weight"] == opt
    print(f"local search reached the optimum in {hits}/{total} runs (3000 steps each)")


def test_ls_reductions(build: str, cases: int) -> None:
    """Graphs rich in twins and dominated vertices: the C++ reduction counts must match the
    independent Python transcription (restrictions()), and the local search with --verify
    (which also checks every value against its cap) must stay feasible and >= optimum."""
    ls_exe = find_exe(build, "drdp_ls")
    if not ls_exe:
        print(f"(skipping reduction cross-checks: drdp_ls not found in {build})")
        return
    import json
    rng = random.Random(31)
    hits = total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for case in range(cases):
            n, edges = random_graph_with_twins(rng, max_n=rng.choice([12, 30]))
            gpath, sol = os.path.join(tmp, "g.col"), os.path.join(tmp, "s.txt")
            write_dimacs(gpath, n, edges)
            g = drdp_lib.read_graph(gpath)
            opt = exact.solve_ilp(g)["objective"]
            restrictions(n, edges)
            want = dict(restrictions.counts)
            out = subprocess.run([ls_exe, gpath, "--seed", "1", "--max-steps", "2000", "--time", "30",
                                  "--verify", "--out", sol], capture_output=True, text=True)
            expect(out.returncode == 0, f"reduction case {case}: exit {out.returncode} {out.stderr.strip()}")
            if out.returncode != 0:
                continue
            rep = json.loads(out.stdout.strip().splitlines()[-1])
            for k, v in want.items():
                expect(rep[k] == v, f"reduction case {case}: C++ {k}={rep[k]}, Python {v}; n={n} edges={edges}")
            chk = drdp_lib.check(g, drdp_lib.read_labeling(sol))
            expect(chk["feasible"] and chk["weight"] >= opt, f"reduction case {case}: {chk} vs opt {opt}")
            total += 1
            hits += chk["weight"] == opt
    print(f"reduction cross-checks on {cases} twin-rich graphs passed unless listed; "
          f"local search reached the optimum in {hits}/{total} runs (2000 steps each)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=150)
    ap.add_argument("--build", default=os.path.join(ROOT, "build"))
    a = ap.parse_args()
    test_readers()
    test_exact_and_checker(a.cases)
    test_paths_cycles()
    test_reduction_rules(a.cases * 2)
    test_dominance_rules(a.cases * 2)
    test_ils_semantics()
    test_cpp(a.build, max(10, a.cases // 5))
    test_ls(a.build, max(10, a.cases // 3))
    test_ls_reductions(a.build, max(10, a.cases // 3))
    print(f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
