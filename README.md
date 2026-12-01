# DRLS: local search for the double Roman domination problem

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24709347.svg)](https://doi.org/10.5281/zenodo.24709347)

This repository contains the code, the instance-preparation scripts and the raw results of
the paper

> Xinrui Feng. *An efficient local search for the double Roman domination problem with
> deficiency scoring and lossless-decrease tracking.* Submitted to Frontiers of Computer
> Science, 2026.

A double Roman dominating function (DRDF) of a graph assigns 0, 1, 2 or 3 to every vertex so
that each vertex of value 0 has a neighbour of value 3 or two neighbours of value 2, and
each vertex of value 1 has a neighbour of value at least 2; the problem asks for one of
minimum total value. DRLS is a local search over the values {0, 2, 3} with a deficiency
score, exact tracking of lossless decreases, reduction rules, configuration checking,
constraint weighting and sampled move selection (see the paper).

## Contents

| Path | Content |
|---|---|
| `src/`, `apps/` | C++17 sources: graph reader, DRDF checker, greedy construction, reductions, local search; programs `drdp_ls`, `drdp_check`, `drdp_greedy`, `drdp_convert` |
| `tests/` | small test graphs |
| `tools/` | Python scripts: independent checker, experiment runners, ILP model (HiGHS), instance preparation, analysis of the results |
| `tuning/` | irace configuration and log of the parameter tuning |
| `instances/` | how to obtain the instances, and their checksums (`GRAPH_SHA256.txt`) |
| `results/` | raw results of all experiments in the paper (`formal.zip`), see `results/README.md` |

## Building

Windows (MinGW-w64 g++; this is how the programs for the paper were built, with g++ 16.2.0):

```
powershell -ExecutionPolicy Bypass -File build.ps1
```

Linux or macOS: `sh build.sh` (not tested by us), or CMake with `CMakeLists.txt`.
The programs are written to `build/`.

Python 3 with the packages in `requirements.txt` is needed for the tools.

## Running DRLS

```
build/drdp_ls GRAPH.mtx --seed 1 --time 10 --out solution.sol --trace auto
```

The graph can be a Matrix Market file (`.mtx`), a DIMACS file or an edge list. The program
prints one JSON line with the best weight, the time to the best solution, the number of
steps and the reduction statistics, and writes the best solution (one value per vertex)
to `--out`; `--trace auto` writes the time and weight of every improvement to
`<out>.trace`. The time limit includes the reductions and the construction, but not reading
the graph. The best solution is checked from scratch before it is printed.

Ablation switches used in the paper: `--no-redundant` (no lossless-decrease tracking),
`--binary-score`, `--no-reduce --no-twins --no-dominance` (no reductions R2/R3/R4),
`--no-weights`, `--no-cc`, `--no-absorb`. The default parameters are the irace
configuration of the paper (`--bms 90 --bms-frac 0.6778`, unweighted decreases on graphs with
at least 10^5 vertices). Run `build/drdp_ls` without arguments for all options.

An independent check of a solution:

```
python tools/check_solution.py GRAPH.mtx solution.sol
```

## Reproducing the paper

1. Build the programs (above).
2. Prepare the instances: `python tools/prepare_instances.py --dromdp ... --snap-raw ...`
   (see `instances/README.md`). It verifies every file against `instances/GRAPH_SHA256.txt`.
3. Run the experiments: `python tools/formal_run.py --ils-work ASCII_ONLY_FOLDER`. This runs
   all batches of the paper one after the other (about three days on our machine) and can be
   restarted after an interruption. The ILS batches need Java 21 and `DROMDP.jar` from the
   repository of the ILS paper (set `DRLS_JAVA` and `DRLS_ILS_JAR` if they are not found);
   `--only NAME,...` runs selected batches (`--list` shows them).
4. Analyse: `python tools/analyze_formal.py` recomputes all numbers, tables and figures of the
   experimental section from `results/formal/`.

To reproduce only the analysis, unzip `results/formal.zip` into `results/` and run step 4.
Its output matches the numbers in the paper exactly.

The experiments of the paper were run on a VMware virtual machine with 8 cores and 16 GB of
memory on an Intel Core i9-14900 host, under Windows 11. All solutions were verified by the
independent Python checker.

## How to cite

If you use DRLS, its code or its data, please cite the paper (the reference will be
updated when it is published):

```bibtex
@article{Feng2026DRLS,
  author  = {Xinrui Feng},
  title   = {An efficient local search for the double {Roman} domination problem with
             deficiency scoring and lossless-decrease tracking},
  journal = {Frontiers of Computer Science},
  year    = {2026},
  note    = {Submitted}
}
```

GitHub's "Cite this repository" button gives the same information from `CITATION.cff`.
Every release of this repository is archived on Zenodo; the DOI
[10.5281/zenodo.24709347](https://doi.org/10.5281/zenodo.24709347) refers to all versions
and always resolves to the latest one.

## License

The code and the result files in this repository are released under the MIT license
(`LICENSE`). The benchmark instances are not included; see `instances/README.md` for their
sources.
