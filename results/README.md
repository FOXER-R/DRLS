# Results of the experiments in the paper

`formal.zip` holds the raw results of all experiments reported in the paper. Unzip it here
(`results/formal/`) and run

```
python tools/analyze_formal.py
```

to recompute every number, table and figure of the experimental section (written to
`results/formal/analysis/`; LaTeX tables and macros to `results/formal/analysis/tex/`).

Contents of `formal/`:

| Path | Content |
|---|---|
| `ls_HB/`, `ls_Big/`, `ls_snap/`, `ls_syn/` | DRLS runs: `runs.jsonl` (one record per run: command, solver output, independent feasibility check) and `solutions/*.trace` (time and weight of every improvement). Solution files (`*.sol`) are included for HB and Big. |
| `ils_HB.jsonl`, `ils_Big.jsonl` | the 20 executions of the ILS jar per instance (value and time of each), one record per instance |
| `ilp_*.jsonl`, `ilp_*_solutions/` | HiGHS: best solution, lower bound, status; solutions where found |
| `abl_hard_*/`, `abl_large_*/` | ablation runs (records and traces); `*__run1_slowed` is the first run of a pair that was repeated because of a measured slowdown (see the paper) |
| `schedule_log.jsonl`, `_logs/` | per-batch start/end times, calibration runs and power events; console logs |
| `analysis/` | the report and CSV files produced by `tools/analyze_formal.py` |

Other files: `hard_subset.txt` (the 44 instances of the hard ablation set),
`instance_stats/HB_exact_vs_ils.csv` (bounds and optima of the HB instances computed with
HiGHS, and the values reported for ILS and ACO, used in Section 6.2 of the paper),
`diagnostics_v4/` (the diagnostic runs quoted in Sections 5.5 and 5.6, with their commands).

Machine-specific paths in the records were replaced by `<project>`, `<home>`,
`<local-appdata>` and `<ils-work>`. The solution files of the large graphs (about 1 GB) are
not included; they are available from the author on request.
