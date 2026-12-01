"""Statistics, tables and figures for the formal experiments (results/formal).

    python -I tools/analyze_formal.py [--formal results/formal] [--out results/formal/analysis]
        [--tex ../paper/generated] [--exact ../external/instance_stats/HB_exact_vs_ils.csv]
        [--bounds FILE.jsonl ...] [--calib-ref 557000]

Run from the drdp folder. Only finished result files are read, and every part whose inputs
are missing is skipped with a note, so the script can run while the queue is still going.

Outputs (in --out unless noted):
  report.md        readable summary of every part, with the checks
  *.csv            per-instance data behind each table
  fig_*.pdf        figures
  --tex folder:    numbers.tex (\\newcommand macros for numbers quoted in the text) and
                   tab_*.tex (tabular environments that the paper \\input's)

Conventions:
  * Per instance, an algorithm is summarised by the mean and the best value over its runs.
    "Better / equal / worse" counts instances by these values (smaller is better).
  * Paired tests over instances: two-sided Wilcoxon signed-rank test on the per-instance
    means, ties (zero differences) discarded first; scipy then uses the exact distribution for
    up to 50 nonzero differences without tied ranks, and the normal approximation otherwise.
  * Ablation pairs are matched by seed (only seeds present in both batches are used).
  * Reduction shares are means over instances of the per-instance share of vertices.
  * Several variants compared with the full algorithm: Holm-adjusted p-values.
  * Time-aligned value: the best value of a DRLS run at time T (from its .trace file), where
    T is the mean running time of one ILS execution on the same instance.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics as st
import sys
import warnings
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

VARIANTS = ["no_cc", "binary_score", "no_weights", "no_redundant", "no_reductions", "no_absorb"]
VARIANT_TEX = {"no_cc": "no\\_cc", "binary_score": "binary\\_score", "no_weights": "no\\_weights",
               "no_redundant": "no\\_redundant", "no_reductions": "no\\_reductions",
               "no_absorb": "no\\_absorb", "full_repeat": "full\\_repeat"}
CONV_DEFAULT = ["cdde1.mtx", "gre_1107.mtx", "young1c.mtx", "bcsstk21.mtx", "gemat11.mtx", "lshp3466.mtx"]
EPS = 1e-9
# Values published for ILS on the Big set (Casado et al., EAAI 176 (2026) 114775, Table 8: one
# value per instance, about 1800 s on an Apple M4), transcribed by hand as in
# tools/adhoc/paper_table8.py. They come from the original files with duplicate entries.
TABLE8 = {
    "bcspwr10": 3994, "bcsstk15": 672, "bcsstk16": 436, "bcsstk17": 2041, "bcsstk18": 5511, "bcsstk21": 2043,
    "bcsstk24": 291, "bcsstk25": 4561, "bcsstk28": 315, "bcsstk29": 1757, "bcsstk33": 468, "bcsstm21": 7200,
    "bcsstm24": 7124, "bcsstm25": 30878, "gemat1": 1783, "gemat11": 1508, "gemat12": 1514, "lns_3937": 1719,
    "lnsp3937": 1719, "lock3491": 399, "lshp3466": 1752, "man_5976": 790, "saylr4": 2140, "sherman3": 5474,
}


# ----------------------------------------------------------------------------- loading
def load_ls(batch_dir: str) -> dict[str, list[dict]] | None:
    """instance -> list of runs (one dict per seed) of a run_experiments.py batch."""
    path = os.path.join(batch_dir, "runs.jsonl")
    if not os.path.exists(path):
        return None
    runs: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            s = r.get("solver") or {}
            ok = (r.get("exit_code") == 0 and r.get("weight_matches") is True
                  and (r.get("check") or {}).get("feasible") is True)
            runs[r["instance"]].append({
                "seed": r["seed"], "ok": ok, "weight": s.get("weight"), "steps": s.get("steps"),
                "ttb": s.get("time_to_best_s"), "time": s.get("time_s"), "n": s.get("n"), "m": s.get("m"),
                "fixed": s.get("fixed_vertices"), "r2": s.get("r2_fixed"), "twin": s.get("twin_zero"),
                "no3": s.get("no_three"), "limit": s.get("time_limit"),
                "trace": os.path.join(batch_dir, "solutions", f"{r['instance']}__s{r['seed']}.sol.trace"),
            })
    for k in runs:
        runs[k].sort(key=lambda x: x["seed"])
    return dict(runs)


def load_ils(path: str) -> dict[str, dict] | None:
    if not os.path.exists(path):
        return None
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["instance"]] = {"ofs": [x["of"] for x in r["runs"]], "times": [x["time_s"] for x in r["runs"]],
                                  "complete": r.get("complete"), "timed_out": r.get("timed_out")}
    return out


def load_jsonl_by_instance(path: str) -> dict[str, dict] | None:
    if not os.path.exists(path):
        return None
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["instance"]] = r
    return out


def load_exact(path: str) -> dict[str, dict]:
    """HB_exact_vs_ils.csv: proven optimum / bounds on the simple (cleaned) graphs."""
    out = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    out[row["instance"]] = {"lb": float(row["simple_lb"]), "ub": float(row["simple_ub"]),
                                            "opt": row["simple_optimal"].strip() == "True"}
                except (KeyError, ValueError):
                    pass
    return out


def read_trace(path: str) -> list[tuple[float, int]]:
    pts = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                p = line.split()
                if len(p) == 2:
                    pts.append((float(p[0]), int(p[1])))
    return pts


def value_at(trace: list[tuple[float, int]], t: float) -> int | None:
    v = None
    for ti, wi in trace:
        if ti <= t:
            v = wi
        else:
            break
    return v


def time_to(trace: list[tuple[float, int]], target: float) -> float:
    for ti, wi in trace:
        if wi <= target + EPS:
            return ti
    return math.inf


# ----------------------------------------------------------------------------- formatting
def tnum(x: float | int | None, nd: int = 0) -> str:
    """Number for LaTeX text: thin spaces as thousands separators."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{x:,.{nd}f}".replace(",", "\\,")
    return s


def tp(p: float | None) -> str:
    if p is None:
        return "--"
    if p < 1e-3:
        e = math.floor(math.log10(p))
        m = p / 10 ** e
        return f"\\ensuremath{{{m:.1f}\\times10^{{{e}}}}}"  # usable in and outside math mode
    return f"{p:.2g}"


def mp(p: float | None) -> str:
    """Same as tp, for markdown."""
    return "--" if p is None else (f"{p:.2e}" if p < 1e-3 else f"{p:.3g}")


def wtl(a: list[float], b: list[float]) -> tuple[int, int, int]:
    """Counts of a < b, a == b, a > b (a better / equal / worse)."""
    w = sum(1 for x, y in zip(a, b) if x < y - EPS)
    l = sum(1 for x, y in zip(a, b) if x > y + EPS)
    return w, len(a) - w - l, l


def wilcox(a: list[float], b: list[float]) -> float | None:
    d = [x - y for x, y in zip(a, b) if abs(x - y) > EPS]
    if not d:
        return None
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(ps: list[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    adj: list[float | None] = [None] * len(ps)
    running = 0.0
    m = len(order)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def tex_name(inst: str) -> str:
    return "\\texttt{" + inst[:-4].replace("_", "\\_") + "}" if inst.endswith(".mtx") else inst


class Out:
    def __init__(self, out_dir: str, tex_dir: str):
        self.out_dir, self.tex_dir = out_dir, tex_dir
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(tex_dir, exist_ok=True)
        self.md: list[str] = []
        self.macros: dict[str, str] = {}

    def h(self, title: str):
        self.md += ["", f"## {title}", ""]

    def p(self, line: str = ""):
        self.md.append(line)

    def macro(self, name: str, value):
        assert name.isalpha(), name
        self.macros[name] = str(value)

    def tex(self, name: str, text: str):
        with open(os.path.join(self.tex_dir, name), "w", encoding="utf-8") as fh:
            fh.write("% generated by drdp/tools/analyze_formal.py -- do not edit\n" + text)

    def csv(self, name: str, header: list[str], rows: list[list]):
        with open(os.path.join(self.out_dir, name), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    def finish(self):
        with open(os.path.join(self.out_dir, "report.md"), "w", encoding="utf-8") as fh:
            fh.write("# Formal experiments: analysis report\n\n"
                     "Generated by `drdp/tools/analyze_formal.py`.\n" + "\n".join(self.md) + "\n")
        lines = ["% generated by drdp/tools/analyze_formal.py -- do not edit"]
        for k in sorted(self.macros):
            lines.append(f"\\newcommand{{\\{k}}}{{{self.macros[k]}}}")
        with open(os.path.join(self.tex_dir, "numbers.tex"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- parts
def part_checks(o: Out, formal: str, batches: dict[str, dict], calib_ref: float):
    o.h("Checks")
    o.p("### Solution verification")
    o.p("| batch | instances | runs | runs failing a check |")
    o.p("|---|---|---|---|")
    total_bad = 0
    for name, runs in sorted(batches.items()):
        n_runs = sum(len(v) for v in runs.values())
        bad = sum(1 for v in runs.values() for r in v if not r["ok"])
        total_bad += bad
        o.p(f"| {name} | {len(runs)} | {n_runs} | {bad} |")
    o.p("")
    o.p(f"Runs failing a check (exit code, independent feasibility check, weight match): **{total_bad}**.")
    o.macro("numRunsFailed", total_bad)
    o.macro("numRunsTotal", tnum(sum(len(v) for b in batches.values() for v in b.values())))

    o.p("")
    o.p(f"### Calibration (bcsstk17, seed 1, 10 s; reference {calib_ref:.0f} steps)")
    path = os.path.join(formal, "schedule_log.jsonl")
    if not os.path.exists(path):
        o.p("schedule_log.jsonl missing.")
        return
    o.p("| batch | hours | steps before | steps after | ratio before | ratio after | power events | flag |")
    o.p("|---|---|---|---|---|---|---|---|")
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            pre = (r.get("calib_pre") or {}).get("steps")
            post = (r.get("calib_post") or {}).get("steps")
            rp = pre / calib_ref if pre else float("nan")
            ra = post / calib_ref if post else float("nan")
            ev = sum(v for v in (r.get("power_events") or {}).values() if isinstance(v, int))
            flag = "slow/fast" if any(abs(x - 1) > 0.05 for x in (rp, ra) if not math.isnan(x)) else ""
            if ev:
                flag += " events"
            o.p(f"| {r['batch']} | {r['hours']:.2f} | {pre} | {post} | {rp:.2f} | {ra:.2f} | {ev} | {flag} |")
    o.p("")
    o.p("Power events count Kernel-Power 42, Power-Troubleshooter 1 and Kernel-General 1 (time "
        "change; NTP corrections are also counted here).")

    o.p("")
    o.p("### Run-level slowdowns")
    o.p("Instances whose step counts are stable across seeds (interquartile range below 5% of the "
        "median); runs with fewer than 0.9 x the median steps of their instance are counted as slowed.")
    o.p("| batch | stable instances | runs on them | slowed runs |")
    o.p("|---|---|---|---|")
    for name, runs in sorted(batches.items()):
        stable = slowed = nr = 0
        for v in runs.values():
            steps = [r["steps"] for r in v if r["steps"]]
            if len(steps) < 4:
                continue
            q = st.quantiles(steps, n=4)
            med = st.median(steps)
            if med <= 0 or (q[2] - q[0]) / med >= 0.05:
                continue
            stable += 1
            nr += len(steps)
            slowed += sum(1 for s in steps if s < 0.9 * med)
        o.p(f"| {name} | {stable} | {nr} | {slowed} |")


def ls_summary(v: list[dict]) -> dict:
    w = [r["weight"] for r in v]
    return {"best": min(w), "mean": st.mean(w), "sd": st.stdev(w) if len(w) > 1 else 0.0,
            "ttb": st.mean(r["ttb"] for r in v), "steps": st.mean(r["steps"] for r in v),
            "n": v[0]["n"], "m": v[0]["m"], "runs": len(v)}


def part_ils(o: Out, set_name: str, ls: dict, ils: dict, exact: dict, ilp: dict | None,
             agg: dict) -> dict | None:
    o.h(f"DRLS against ILS on {set_name}")
    if ls is None or ils is None:
        o.p("Missing DRLS or ILS results; skipped.")
        return None
    rows = []
    a_mean, b_mean, a_best, b_best, a_al, no_ils, late = [], [], [], [], [], [], 0
    csv_rows = []
    for inst in sorted(ls):
        s = ls_summary(ls[inst])
        e = ils.get(inst)
        if not e or not e["ofs"]:
            no_ils.append(inst)
            csv_rows.append([inst, s["n"], s["m"], s["best"], f"{s['mean']:.2f}", f"{s['sd']:.2f}", f"{s['ttb']:.3f}",
                             "", 0, "", "", "", ""])
            continue
        T = st.mean(e["times"])
        al = []
        for r in ls[inst]:
            tr = read_trace(r["trace"])
            v = value_at(tr, T)
            if v is None:  # no solution yet at T: take the first one (counted)
                late += 1
                v = tr[0][1] if tr else r["weight"]
            al.append(v)
        im, ib = st.mean(e["ofs"]), min(e["ofs"])
        alm = st.mean(al)
        a_mean.append(s["mean"]); b_mean.append(im); a_best.append(s["best"]); b_best.append(ib); a_al.append(alm)
        rows.append((inst, s, e, T, alm))
        csv_rows.append([inst, s["n"], s["m"], s["best"], f"{s['mean']:.2f}", f"{s['sd']:.2f}", f"{s['ttb']:.3f}",
                         f"{alm:.2f}", len(e["ofs"]), ib, f"{im:.2f}", f"{T:.3f}",
                         "timeout" if e["timed_out"] else ""])
    o.csv(f"ils_{set_name}.csv", ["instance", "n", "m", "drls_best", "drls_mean", "drls_sd", "drls_mean_time_to_best",
                                  "drls_mean_at_T", "ils_runs", "ils_best", "ils_mean", "ils_mean_time_T", "ils_note"],
          csv_rows)
    wm, wb, wa = wtl(a_mean, b_mean), wtl(a_best, b_best), wtl(a_al, b_mean)
    pm, pb, pa = wilcox(a_mean, b_mean), wilcox(a_best, b_best), wilcox(a_al, b_mean)
    times = [st.mean(e["times"]) for _, _, e, _, _ in rows]
    o.p(f"Instances: {len(ls)}; with at least one ILS execution: {len(rows)}; without: {len(no_ils)} "
        f"({', '.join(no_ils) if no_ils else '-'}).")
    o.p("")
    o.p("| comparison | DRLS better | equal | ILS better | Wilcoxon p |")
    o.p("|---|---|---|---|---|")
    o.p(f"| mean over runs | {wm[0]} | {wm[1]} | {wm[2]} | {mp(pm)} |")
    o.p(f"| best over runs | {wb[0]} | {wb[1]} | {wb[2]} | {mp(pb)} |")
    o.p(f"| DRLS at ILS mean time vs ILS mean | {wa[0]} | {wa[1]} | {wa[2]} | {mp(pa)} |")
    o.p("")
    o.p(f"Sum of per-instance means: DRLS {sum(a_mean):.1f}, ILS {sum(b_mean):.1f}. ILS mean time per "
        f"execution: median {st.median(times):.2f} s, max {max(times):.1f} s. DRLS runs with no solution "
        f"yet at T (first solution used): {late}.")
    P = set_name
    o.macro(f"num{P}Inst", len(ls)); o.macro(f"num{P}Cmp", len(rows)); o.macro(f"num{P}NoIls", len(no_ils))
    for tag, (w, t, l), p in (("Mean", wm, pm), ("Best", wb, pb), ("Al", wa, pa)):
        o.macro(f"num{P}{tag}Better", w); o.macro(f"num{P}{tag}Equal", t); o.macro(f"num{P}{tag}Worse", l)
        o.macro(f"num{P}{tag}P", tp(p))
    o.macro(f"num{P}IlsMedTime", f"{st.median(times):.2g}" if st.median(times) < 10 else f"{st.median(times):.0f}")
    o.macro(f"num{P}IlsMaxTime", f"{max(times):.0f}")
    agg["mean_a"] += a_mean; agg["mean_b"] += b_mean; agg["al_a"] += a_al; agg["best_a"] += a_best
    agg["best_b"] += b_best; agg["no_ils"] += no_ils

    # gap to proven optimum / lower bound (HB, from the HiGHS runs in the instance statistics)
    if exact:
        opt = [(inst, s, e) for inst, s, e, _, _ in rows if inst in exact and exact[inst]["opt"]]
        if opt:
            ls_best_opt = sum(1 for inst, s, _ in opt if s["best"] <= exact[inst]["ub"] + EPS)
            ls_all_opt = sum(1 for inst, s, _ in opt if s["mean"] <= exact[inst]["ub"] + EPS)
            ils_best_opt = sum(1 for inst, _, e in opt if min(e["ofs"]) <= exact[inst]["ub"] + EPS)
            ils_all_opt = sum(1 for inst, _, e in opt if st.mean(e["ofs"]) <= exact[inst]["ub"] + EPS)
            gaps_ls = [100 * (s["mean"] - exact[i]["lb"]) / exact[i]["lb"] for i, s, _, _, _ in rows if i in exact]
            gaps_ils = [100 * (st.mean(e["ofs"]) - exact[i]["lb"]) / exact[i]["lb"] for i, _, e, _, _ in rows
                        if i in exact]
            below = sum(1 for i, s, _, _, _ in rows if i in exact and s["best"] < exact[i]["lb"] - EPS)
            o.p("")
            o.p(f"Proven optima (HiGHS, simple graphs): {len(opt)} instances. Optimum reached by the best of "
                f"the runs: DRLS {ls_best_opt}, ILS {ils_best_opt}; by every run: DRLS {ls_all_opt}, ILS "
                f"{ils_all_opt}. Mean gap of the per-instance mean to the lower bound over {len(gaps_ls)} "
                f"instances: DRLS {st.mean(gaps_ls):.2f}%, ILS {st.mean(gaps_ils):.2f}%. DRLS values below a "
                f"lower bound (must be 0): {below}.")
            o.macro(f"num{P}Opt", len(opt)); o.macro(f"num{P}OptBestDrls", ls_best_opt)
            o.macro(f"num{P}OptAllDrls", ls_all_opt); o.macro(f"num{P}OptBestIls", ils_best_opt)
            o.macro(f"num{P}OptAllIls", ils_all_opt)
            o.macro(f"num{P}GapDrls", f"{st.mean(gaps_ls):.2f}"); o.macro(f"num{P}GapIls", f"{st.mean(gaps_ils):.2f}")

    # per-instance table (supplementary)
    lines = ["\\begin{longtable}{@{}lrrrrrrrrr@{}}", "\\toprule",
             "Instance & $n$ & $m$ & \\multicolumn{3}{c}{ILS} & \\multicolumn{4}{c}{DRLS} \\\\",
             "\\cmidrule(lr){4-6}\\cmidrule(l){7-10}",
             " & & & best & mean & $T$ (s) & best & mean & $t_\\text{best}$ (s) & mean at $T$ \\\\",
             "\\midrule", "\\endhead"]
    for inst in sorted(ls):
        s = ls_summary(ls[inst])
        e = ils.get(inst)
        if e and e["ofs"]:
            T = st.mean(e["times"])
            alm = next(r[4] for r in rows if r[0] == inst)
            ib, im = min(e["ofs"]), st.mean(e["ofs"])
            mark = lambda x, y: f"\\textbf{{{x}}}" if y else x  # noqa: E731
            lines.append(f"{tex_name(inst)} & {s['n']} & {s['m']} & {ib} & {im:.2f} & {T:.2f} & "
                         f"{mark(str(s['best']), s['best'] < ib - EPS)} & {mark(f'{s['mean']:.2f}', s['mean'] < im - EPS)}"
                         f" & {s['ttb']:.2f} & {alm:.2f} \\\\")
        else:
            lines.append(f"{tex_name(inst)} & {s['n']} & {s['m']} & -- & -- & $>3600$ & {s['best']} & "
                         f"{s['mean']:.2f} & {s['ttb']:.2f} & -- \\\\")
    lines += ["\\bottomrule", "\\end{longtable}", ""]
    o.tex(f"tab_ils_{set_name}_full.tex", "\n".join(lines))
    return {"wm": wm, "wb": wb, "wa": wa, "pm": pm, "pb": pb, "pa": pa, "n": len(rows)}


def part_ils_summary(o: Out, res: dict, agg: dict):
    if not agg["mean_a"]:
        return
    wm, wb, wa = wtl(agg["mean_a"], agg["mean_b"]), wtl(agg["best_a"], agg["best_b"]), wtl(agg["al_a"], agg["mean_b"])
    pm, pb, pa = wilcox(agg["mean_a"], agg["mean_b"]), wilcox(agg["best_a"], agg["best_b"]), wilcox(agg["al_a"], agg["mean_b"])
    o.h("DRLS against ILS, all instances together")
    o.p(f"Compared instances: {len(agg['mean_a'])}; without any ILS result: {len(agg['no_ils'])}.")
    o.p(f"Mean: {wm}, p={mp(pm)}; best: {wb}, p={mp(pb)}; aligned: {wa}, p={mp(pa)}.")
    o.macro("numAllCmp", len(agg["mean_a"])); o.macro("numAllNoIls", len(agg["no_ils"]))
    o.macro("numAllInst", len(agg["mean_a"]) + len(agg["no_ils"]))
    for tag, (w, t, l), p in (("Mean", wm, pm), ("Best", wb, pb), ("Al", wa, pa)):
        o.macro(f"numAll{tag}Better", w); o.macro(f"numAll{tag}Equal", t); o.macro(f"numAll{tag}Worse", l)
        o.macro(f"numAll{tag}P", tp(p))
    lines = []
    for name in ("HB", "Big"):
        r = res.get(name)
        if not r:
            continue
        lines.append(f"{name} & {r['n']} & {r['wm'][0]} / {r['wm'][1]} / {r['wm'][2]} & "
                     f"{r['wb'][0]} / {r['wb'][1]} / {r['wb'][2]} & {tp(r['pm'])} \\\\")
        lines.append(f"{name} aligned & {r['n']} & {r['wa'][0]} / {r['wa'][1]} / {r['wa'][2]} & -- & {tp(r['pa'])} \\\\")
    lines.append("\\midrule")
    lines.append(f"All & {len(agg['mean_a'])} & {wm[0]} / {wm[1]} / {wm[2]} & {wb[0]} / {wb[1]} / {wb[2]} & {tp(pm)} \\\\")
    lines.append(f"All aligned & {len(agg['mean_a'])} & {wa[0]} / {wa[1]} / {wa[2]} & -- & {tp(pa)} \\\\")
    o.tex("tab_ils_summary.tex", "\\begin{tabular}{@{}lrccc@{}}\n\\toprule\n"
          "Set & Instances & Mean & Best & $p$ (mean) \\\\\n\\midrule\n" + "\n".join(lines) +
          "\n\\bottomrule\n\\end{tabular}\n")


def part_ttt(o: Out, sets: list[tuple[str, dict, dict]]):
    """Time to target: target = ILS mean value on the instance. DRLS: time at which a run first
    reaches the target (trace). ILS: an execution reaches it at its finishing time if its value is
    at most the target. Fraction over all runs (20 per instance and algorithm)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = [s for s in sets if s[1] is not None and s[2] is not None]
    if not sets:
        return
    o.h("Time to target")
    # stacked panels, sized for one column of the two-column journal layout
    fig, axes = plt.subplots(len(sets), 1, figsize=(3.5, 2.3 * len(sets)), squeeze=False)
    for ax, (name, ls, ils) in zip(axes[:, 0], sets):
        t_ls, t_ils, n_ls, n_ils = [], [], 0, 0
        for inst, v in ls.items():
            e = ils.get(inst)
            if not e or not e["ofs"]:
                continue
            target = st.mean(e["ofs"])
            for r in v:
                t_ls.append(time_to(read_trace(r["trace"]), target))
            n_ls += len(v)
            for of, t in zip(e["ofs"], e["times"]):
                t_ils.append(t if of <= target + EPS else math.inf)
            n_ils += 20  # executions not completed within the cap never reach it
        grid = np.logspace(-4, 4, 400)
        f_ls = [sum(1 for t in t_ls if t <= g) / n_ls for g in grid]
        f_ils = [sum(1 for t in t_ils if t <= g) / n_ils for g in grid]
        ax.plot(grid, f_ls, label="DRLS", color="#1f5fa8")
        ax.plot(grid, f_ils, label="ILS", color="#c0392b", linestyle="--")
        ax.set_xscale("log")
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel("fraction at target", fontsize=8)
        ax.set_title(f"{name}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="center right", fontsize=7)
        reached_ls = sum(1 for t in t_ls if t < math.inf) / n_ls
        reached_ils = sum(1 for t in t_ils if t < math.inf) / n_ils
        med_ls = st.median([t for t in t_ls if t < math.inf]) if any(t < math.inf for t in t_ls) else float("nan")
        o.p(f"{name}: DRLS runs reaching the ILS mean value: {100 * reached_ls:.1f}% (median time of those "
            f"{med_ls:.3f} s); ILS executions: {100 * reached_ils:.1f}%.")
        o.macro(f"num{name}TttDrls", f"{100 * reached_ls:.1f}"); o.macro(f"num{name}TttIls", f"{100 * reached_ils:.1f}")
        o.macro(f"num{name}TttMedDrls", f"{med_ls:.2g}")
    fig.tight_layout()
    fig.savefig(os.path.join(o.out_dir, "fig_ttt.pdf"))
    fig.savefig(os.path.join(o.tex_dir, "fig_ttt.pdf"))
    plt.close(fig)
    o.p("Figure: fig_ttt.pdf")


def part_convergence(o: Out, ls_all: dict, ils_all: dict, instances: list[str]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = [i for i in instances if i in ls_all]
    if not chosen:
        return
    o.h("Convergence")
    cols = 3
    rows_n = math.ceil(len(chosen) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.0 * cols, 2.9 * rows_n), squeeze=False)
    for ax, inst in zip(axes.flat, chosen):
        runs = ls_all[inst]
        limit = runs[0]["limit"] or max(r["time"] for r in runs)
        grid = np.logspace(-3, math.log10(limit), 200)
        vals = []
        for r in runs:
            tr = read_trace(r["trace"])
            vals.append([value_at(tr, g) if value_at(tr, g) is not None else np.nan for g in grid])
        arr = np.array(vals, dtype=float)
        with warnings.catch_warnings():  # grid points before the first solution are all-NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(arr, axis=0)
            lo, hi = np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)
        ax.fill_between(grid, lo, hi, color="#1f5fa8", alpha=0.15, linewidth=0)
        ax.plot(grid, med, color="#1f5fa8", label="DRLS (median, range)")
        e = ils_all.get(inst)
        if e and e["ofs"]:
            ax.scatter(e["times"], e["ofs"], s=10, color="#c0392b", label="ILS executions", zorder=3)
            ax.axhline(st.mean(e["ofs"]), color="#c0392b", linestyle="--", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_title(inst[:-4] if inst.endswith(".mtx") else inst)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("weight")
        ax.grid(True, alpha=0.3)
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(o.out_dir, "fig_convergence.pdf"))
    fig.savefig(os.path.join(o.tex_dir, "fig_convergence.pdf"))
    plt.close(fig)
    o.p(f"Figure: fig_convergence.pdf ({', '.join(chosen)}).")


def highs_failure(h: dict) -> str | None:
    """'mem.' / 'crash' for a HiGHS run that ended without any solution, else None."""
    if not h or h.get("objective") is not None or h.get("lower_bound") is not None:
        return None
    return "mem." if "MemoryError" in (h.get("stderr_tail") or "") else "crash"


def part_big_highs(o: Out, formal: str, ls: dict | None, ils: dict | None):
    """Big set: DRLS against HiGHS (1200 s) and against the values published for ILS (Table 8)."""
    o.h("Big: DRLS against HiGHS and the published ILS values")
    ilp = load_jsonl_by_instance(os.path.join(formal, "ilp_Big.jsonl"))
    if ls is None or ilp is None:
        o.p("Missing DRLS or HiGHS results; skipped.")
        return
    a, b, opt_hit, opt_n, t8a, t8b, t8_invalid, lines, csv_rows = [], [], 0, 0, [], [], [], [], []
    for inst in sorted(ls):
        s = ls_summary(ls[inst])
        h = ilp.get(inst, {})
        ub, lb = h.get("objective"), h.get("lower_bound")
        if ub is not None and h.get("simple_graph_feasible", True):
            a.append(s["mean"]); b.append(ub)
        if h.get("optimal"):
            opt_n += 1
            opt_hit += s["best"] <= ub + EPS
        t8 = TABLE8.get(inst[:-4])
        bad = t8 is not None and lb is not None and t8 < lb - EPS
        if bad:
            t8_invalid.append(inst[:-4])
        elif t8 is not None:
            t8a.append(s["mean"]); t8b.append(t8)
        e = (ils or {}).get(inst)
        ils_mean = st.mean(e["ofs"]) if e and e["ofs"] else None
        csv_rows.append([inst, s["best"], f"{s['mean']:.2f}", ub, lb, h.get("optimal"), t8, bad,
                         f"{ils_mean:.2f}" if ils_mean is not None else ""])
        t8s = "--" if t8 is None else (f"{t8}$^\\dagger$" if bad else str(t8))
        lines.append(f"{tex_name(inst)} & {s['best']} & {s['mean']:.1f} & "
                     f"{f'{ils_mean:.1f}' if ils_mean is not None else '--'} & {t8s} & "
                     f"{ub if ub is not None else '--'} & {lb if lb is not None else '--'}"
                     f"{'$^*$' if h.get('optimal') else ''} \\\\")
    o.csv("big_highs.csv", ["instance", "drls_best", "drls_mean", "highs_ub", "highs_lb", "highs_optimal",
                            "table8_ils", "table8_below_lb", "ils_rerun_mean"], csv_rows)
    w, p = wtl(a, b), wilcox(a, b)
    w8, p8 = wtl(t8a, t8b), wilcox(t8a, t8b)
    o.p(f"DRLS mean against the HiGHS solution (1200 s), {len(a)} instances: better {w[0]}, equal {w[1]}, "
        f"worse {w[2]}, p={mp(p)}. HiGHS proved optimality on {opt_n}; DRLS reaches the optimum on {opt_hit} of them.")
    o.p(f"Table 8 values below the HiGHS lower bound (infeasible): {len(t8_invalid)} ({', '.join(t8_invalid)}). "
        f"DRLS mean against the other {len(t8a)} published values: better {w8[0]}, equal {w8[1]}, worse {w8[2]}, "
        f"p={mp(p8)}.")
    for tag, (x, y, z), pv in (("BigHighs", w, p), ("BigTableEight", w8, p8)):
        o.macro(f"num{tag}Better", x); o.macro(f"num{tag}Equal", y); o.macro(f"num{tag}Worse", z)
        o.macro(f"num{tag}P", tp(pv))
    o.macro("numBigHighsOpt", opt_n); o.macro("numBigHighsOptHit", opt_hit)
    o.macro("numBigTableEightInvalid", len(t8_invalid)); o.macro("numBigTableEightCmp", len(t8a))
    o.tex("tab_big_highs.tex", "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
          "Instance & \\multicolumn{2}{c}{DRLS} & ILS & ILS & \\multicolumn{2}{c}{HiGHS} \\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(l){6-7}\n"
          " & best & mean & (ours) & (Table 8) & UB & LB \\\\\n\\midrule\n" + "\n".join(lines) +
          "\n\\bottomrule\n\\end{tabular}\n")


def part_large(o: Out, formal: str, bounds: dict[str, float]):
    o.h("Large graphs: DRLS against HiGHS")
    parts = [("SNAP", load_ls(os.path.join(formal, "ls_snap")), load_jsonl_by_instance(os.path.join(formal, "ilp_snap.jsonl"))),
             ("SYN", load_ls(os.path.join(formal, "ls_syn")), load_jsonl_by_instance(os.path.join(formal, "ilp_syn.jsonl")))]
    lines, csv_rows = [], []
    cnt = {"better": 0, "worse": 0, "fail": 0, "opt": 0, "nolb": 0}
    for name, ls, ilp in parts:
        if ls is None:
            o.p(f"{name}: no DRLS results yet.")
            continue
        if ilp is None:
            o.p(f"{name}: no HiGHS results yet; HiGHS columns empty.")
        for inst in sorted(ls, key=lambda k: ls[k][0]["n"]):
            s = ls_summary(ls[inst])
            h = (ilp or {}).get(inst, {})
            ub = h.get("objective") if h.get("simple_graph_feasible", True) else None
            lb = h.get("lower_bound")
            lb_all = max([x for x in (lb, bounds.get(inst)) if x is not None], default=None)
            gap = 100 * (s["mean"] - lb_all) / lb_all if lb_all else None
            vs = 100 * (s["mean"] - ub) / ub if ub else None
            fail = highs_failure(h)
            ub_s = tnum(ub) if ub is not None else (fail or "--")
            if h.get("optimal"):
                ub_s += "$^*$"
                cnt["opt"] += 1
            if fail:
                cnt["fail"] += 1
            elif ub is not None:
                cnt["better" if s["mean"] < ub - EPS else "worse"] += 1
            if h and not lb:
                cnt["nolb"] += 1  # HiGHS without a useful (nonzero) lower bound
            o.p(f"- {inst}: DRLS mean {s['mean']:.1f} (best {s['best']}); HiGHS UB {ub} LB {lb}"
                f"{' optimal' if h.get('optimal') else ''}{' ' + fail if fail else ''}; gap to LB "
                f"{f'{gap:.2f}%' if gap is not None else '-'}; vs HiGHS {f'{vs:+.2f}%' if vs is not None else '-'}")
            csv_rows.append([name, inst, s["n"], s["m"], s["best"], f"{s['mean']:.1f}", f"{s['sd']:.1f}",
                             f"{s['ttb']:.1f}", f"{s['steps']:.0f}", ub, lb, bounds.get(inst),
                             h.get("optimal"), h.get("time_s"), h.get("message", "")[:80] if h else ""])
            lines.append(f"{tex_name(inst)} & {tnum(s['n'])} & {tnum(s['m'])} & {tnum(s['best'])} & "
                         f"{tnum(s['mean'], 1)} & {tnum(s['sd'], 1)} & {s['ttb']:.0f} & "
                         f"{ub_s} & {tnum(lb_all) if lb_all is not None else '--'} & "
                         f"{f'{gap:.2f}' if gap is not None else '--'} & {f'{vs:+.2f}' if vs is not None else '--'} \\\\")
        lines.append("\\midrule")
    if lines and lines[-1] == "\\midrule":
        lines.pop()
    o.csv("large.csv", ["set", "instance", "n", "m", "drls_best", "drls_mean", "drls_sd", "drls_mean_ttb",
                        "drls_mean_steps", "highs_ub", "highs_lb", "lp_bound", "highs_optimal", "highs_time_s",
                        "highs_message"], csv_rows)
    o.p(f"{len(csv_rows)} graphs; see large.csv. DRLS mean better than the HiGHS solution: {cnt['better']}, "
        f"worse: {cnt['worse']}; HiGHS failed: {cnt['fail']}; HiGHS proved optimality: {cnt['opt']}; "
        f"HiGHS without a nonzero lower bound (incl. failures): {cnt['nolb']}.")
    for k, v in cnt.items():
        o.macro(f"numLargeHighs{k.title()}", v)
    o.macro("numLargeGraphs", len(csv_rows))
    o.tex("tab_large.tex", "\\begin{tabular}{@{}lrrrrrrrrrr@{}}\n\\toprule\n"
          "Graph & $n$ & $m$ & \\multicolumn{4}{c}{DRLS} & \\multicolumn{2}{c}{HiGHS} & Gap & vs.\\ HiGHS \\\\\n"
          "\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}\n"
          " & & & best & mean & sd & $t_\\text{best}$ & UB & LB & (\\%) & (\\%) \\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def part_reductions(o: Out, sets: list[tuple[str, dict | None]]):
    o.h("Reductions")
    o.p("Share of vertices per instance (one run per instance; the reductions do not depend on the seed): "
        "isolated, fixed by R2 (supports and leaves), fixed to 0 by R3, value 3 forbidden by R4.")
    o.p("| set | instances | isolated % | R2 % | R3 % | R4 % | fixed in total % (max) |")
    o.p("|---|---|---|---|---|---|---|")
    lines = []
    for name, ls in sets:
        if ls is None:
            continue
        iso, r2, r3, r4, fx = [], [], [], [], []
        for v in ls.values():
            r = v[0]
            n = r["n"]
            if not n:
                continue
            iso.append(100 * (r["fixed"] - r["r2"] - r["twin"]) / n)
            r2.append(100 * r["r2"] / n); r3.append(100 * r["twin"] / n); r4.append(100 * r["no3"] / n)
            fx.append(100 * r["fixed"] / n)
        o.p(f"| {name} | {len(fx)} | {st.mean(iso):.1f} | {st.mean(r2):.1f} | {st.mean(r3):.1f} | {st.mean(r4):.1f} | "
            f"{st.mean(fx):.1f} ({max(fx):.1f}) |")
        lines.append(f"{name} & {len(fx)} & {st.mean(iso):.1f} & {st.mean(r2):.1f} & {st.mean(r3):.1f} & "
                     f"{st.mean(r4):.1f} & {st.mean(fx):.1f} & {max(fx):.1f} \\\\")
    o.tex("tab_reductions.tex", "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n"
          "Set & Instances & Isolated & R2 & R3 & R4 & \\multicolumn{2}{c}{Fixed} \\\\\n"
          "\\cmidrule(l){7-8}\n & & (\\%) & (\\%) & (\\%) & (\\%) & mean (\\%) & max (\\%) \\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def part_ablation(o: Out, formal: str, prefix: str):
    o.h(f"Ablation ({prefix})")
    full = load_ls(os.path.join(formal, f"abl_{prefix}_full"))
    if full is None:
        o.p("No results for the full algorithm yet; skipped.")
        return
    names, ps, rows = [], [], []
    for v in VARIANTS + ["full_repeat"]:
        var = load_ls(os.path.join(formal, f"abl_{prefix}_{v}"))
        if var is None:
            continue
        # paired by seed: only the seeds that both have (a batch may still be running)
        a, b, common = [], [], []
        for i in sorted(set(full) & set(var)):
            fa = {r["seed"]: r["weight"] for r in full[i]}
            fb = {r["seed"]: r["weight"] for r in var[i]}
            seeds = sorted(set(fa) & set(fb))
            if seeds:
                common.append(i)
                a.append(st.mean(fa[s] for s in seeds))
                b.append(st.mean(fb[s] for s in seeds))
        rel = [100 * (y - x) / x for x, y in zip(a, b) if x > 0]
        w = wtl(a, b)
        p = wilcox(a, b)
        names.append(v)
        ps.append(p if v != "full_repeat" else None)
        rows.append((v, len(common), w, p, sum(a), sum(b), st.mean(rel) if rel else 0.0, max(rel) if rel else 0.0))
    adj = holm(ps)
    o.p("Per-instance means of the full algorithm (A) against each variant (B); 'A better' counts instances "
        "where the full algorithm has the smaller mean. Holm adjustment over the variants (not the A/A control).")
    o.p("")
    o.p("| variant | instances | A better | equal | B better | p | p (Holm) | sum A | sum B | mean rel. diff % | max % |")
    o.p("|---|---|---|---|---|---|---|---|---|---|---|")
    lines = []
    for (v, n, w, p, sa, sb, mr, xr), pa in zip(rows, adj):
        mr = 0.0 if abs(mr) < 0.005 else mr  # no "-0.00"
        o.p(f"| {v} | {n} | {w[0]} | {w[1]} | {w[2]} | {mp(p)} | {mp(pa)} | {sa:.1f} | {sb:.1f} | {mr:+.2f} | {xr:+.2f} |")
        lines.append(f"\\texttt{{{VARIANT_TEX[v]}}} & {w[0]} / {w[1]} / {w[2]} & {tp(p)} & "
                     f"{tp(pa) if v != 'full_repeat' else '--'} & {mr:+.2f} \\\\")
        key = "".join(ch for ch in v.title() if ch.isalpha())
        o.macro(f"numAbl{prefix.title()}{key}Better", w[0]); o.macro(f"numAbl{prefix.title()}{key}Equal", w[1])
        o.macro(f"numAbl{prefix.title()}{key}Worse", w[2]); o.macro(f"numAbl{prefix.title()}{key}P", tp(p))
        o.macro(f"numAbl{prefix.title()}{key}Diff", w[0] + w[2])  # instances with different means
    if rows:
        o.macro(f"numAbl{prefix.title()}Inst", rows[0][1])
    o.tex(f"tab_ablation_{prefix}.tex", "\\begin{tabular}{@{}lcccr@{}}\n\\toprule\n"
          "Variant & Full better / equal / worse & $p$ & $p$ (Holm) & Mean diff.\\ (\\%) \\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def part_instances(o: Out, sets: list[tuple[str, dict | None]]):
    o.h("Instance sets")
    o.p("| set | instances | n | m |")
    o.p("|---|---|---|---|")
    for name, ls in sets:
        if ls is None:
            continue
        ns = [v[0]["n"] for v in ls.values()]
        ms = [v[0]["m"] for v in ls.values()]
        o.p(f"| {name} | {len(ls)} | {min(ns)}-{max(ns)} | {min(ms)}-{max(ms)} |")
        o.macro(f"num{name}NMin", tnum(min(ns))); o.macro(f"num{name}NMax", tnum(max(ns)))
        o.macro(f"num{name}MMin", tnum(min(ms))); o.macro(f"num{name}MMax", tnum(max(ms)))


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formal", default=os.path.join(ROOT, "results", "formal"))
    ap.add_argument("--out", default=None, help="default: <formal>/analysis")
    ap.add_argument("--tex", default=os.path.join(ROOT, "results", "formal", "analysis", "tex"))
    ap.add_argument("--exact", default=os.path.join(ROOT, "results", "instance_stats", "HB_exact_vs_ils.csv"))
    ap.add_argument("--bounds", nargs="*", default=[], help="JSONL files with instance and lp_bound/lower_bound")
    ap.add_argument("--calib-ref", type=float, default=557000.0)
    ap.add_argument("--conv", default=",".join(CONV_DEFAULT), help="instances for the convergence figure")
    a = ap.parse_args()
    out = a.out or os.path.join(a.formal, "analysis")
    o = Out(out, a.tex)

    ls_hb = load_ls(os.path.join(a.formal, "ls_HB"))
    ls_big = load_ls(os.path.join(a.formal, "ls_Big"))
    ls_snap = load_ls(os.path.join(a.formal, "ls_snap"))
    ls_syn = load_ls(os.path.join(a.formal, "ls_syn"))
    ils_hb = load_ils(os.path.join(a.formal, "ils_HB.jsonl"))
    ils_big = load_ils(os.path.join(a.formal, "ils_Big.jsonl"))
    exact = load_exact(a.exact)
    bounds: dict[str, float] = {}
    for bf in a.bounds:
        for inst, r in (load_jsonl_by_instance(bf) or {}).items():
            b = r.get("lp_bound", r.get("lower_bound"))
            if b is not None:
                bounds[inst] = max(bounds.get(inst, 0), float(b))

    batches = {}
    for d in sorted(os.listdir(a.formal)):
        if d.startswith(("ls_", "abl_")):
            r = load_ls(os.path.join(a.formal, d))
            if r:
                batches[d] = r
    part_checks(o, a.formal, batches, a.calib_ref)
    part_instances(o, [("HB", ls_hb), ("Big", ls_big), ("SNAP", ls_snap), ("SYN", ls_syn)])

    agg = defaultdict(list)
    res = {}
    for name, ls, ils in (("HB", ls_hb, ils_hb), ("Big", ls_big, ils_big)):
        r = part_ils(o, name, ls, ils, exact if name == "HB" else {}, None, agg)
        if r:
            res[name] = r
    part_ils_summary(o, res, agg)
    part_ttt(o, [("HB", ls_hb, ils_hb), ("Big", ls_big, ils_big)])
    ls_all = {**(ls_hb or {}), **(ls_big or {})}
    ils_all = {**(ils_hb or {}), **(ils_big or {})}
    part_convergence(o, ls_all, ils_all, [x for x in a.conv.split(",") if x])
    part_big_highs(o, a.formal, ls_big, ils_big)
    part_large(o, a.formal, bounds)
    part_reductions(o, [("HB", ls_hb), ("Big", ls_big), ("SNAP", ls_snap), ("SYN", ls_syn)])
    part_ablation(o, a.formal, "hard")
    part_ablation(o, a.formal, "large")
    o.finish()
    print(f"report: {os.path.join(out, 'report.md')}\ntex: {a.tex}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
