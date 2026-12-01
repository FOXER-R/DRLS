"""Rebuild every instance used in the paper from its public source and check it against
instances/GRAPH_SHA256.txt (checksums of the graph lines, comments excluded).

    python -I tools/prepare_instances.py [--dromdp DIR] [--snap-raw DIR] [--out instances]
        [--converter build/drdp_convert(.exe)]

  --dromdp DIR    a copy of https://github.com/AlejandraCasado/DROMDP (the repository of the
                  ILS paper); its code/instances/HB and code/instances/BigInstances files are
                  cleaned into <out>/clean/HB and <out>/clean/Big. The file sherman3_b.mtx
                  (a dense vector, not a graph) is skipped. We do not redistribute these files.
  --snap-raw DIR  the eight SNAP edge lists (*.txt.gz) listed in instances/README.md; they are
                  converted into <out>/snap with the drdp_convert program (build it first).
  synthetic graphs (<out>/synth) and training graphs (<out>/train) are always regenerated
  with tools/gen_graphs.py and fixed seeds.

At the end every file listed in GRAPH_SHA256.txt that was produced is checked; the script
prints the number of matches and lists any mismatch or missing file.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = [sys.executable, "-I"]


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    p = subprocess.run(cmd)
    if p.returncode != 0:
        sys.exit(f"command failed with exit code {p.returncode}")


def graph_sha256(path: str) -> str:
    """SHA-256 over the lines that do not start with '%' (comments), each ended by '\\n'.
    Comments are skipped because the header of a converted SNAP file names a temporary file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for line in fh:
            if not line.startswith(b"%"):
                h.update(line.rstrip(b"\r\n") + b"\n")
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dromdp", help="copy of the DROMDP repository (for HB and Big)")
    ap.add_argument("--snap-raw", help="folder with the SNAP *.txt.gz files")
    ap.add_argument("--out", default=os.path.join(ROOT, "instances"))
    ap.add_argument("--converter", default=os.path.join(ROOT, "build", "drdp_convert" + (".exe" if os.name == "nt" else "")))
    a = ap.parse_args()
    out = os.path.abspath(a.out)

    if a.dromdp:
        inst = os.path.join(a.dromdp, "code", "instances")
        run(PY + [os.path.join(HERE, "clean_instances.py"), os.path.join(inst, "HB"), os.path.join(out, "clean", "HB")])
        run(PY + [os.path.join(HERE, "clean_instances.py"), os.path.join(inst, "BigInstances"),
                  os.path.join(out, "clean", "Big")])
    if a.snap_raw:
        if not os.path.exists(a.converter):
            sys.exit(f"converter not found: {a.converter} (build the project first)")
        run(PY + [os.path.join(HERE, "convert_snap.py"), a.snap_raw, os.path.join(out, "snap"),
                  "--converter", a.converter])
    gen = PY + [os.path.join(HERE, "gen_graphs.py")]
    # test graphs (seed 1): the five 10^5-vertex graphs, and three 5000-vertex graphs used in
    # the diagnostics of Sections 5.5-5.6
    run(gen + [os.path.join(out, "synth"), "--seed", "1", "--sizes", "100000"])
    run(gen + [os.path.join(out, "synth"), "--seed", "1", "--sizes", "5000", "--families", "ba_m3,cl,rgg"])
    # training graphs for irace (seed 101), disjoint from all test sets
    run(gen + [os.path.join(out, "train"), "--seed", "101", "--sizes", "3000,30000,150000",
               "--families", "ba_m3,cl,rgg,trimesh", "--suffix", "_train"])
    run(gen + [os.path.join(out, "train"), "--seed", "101", "--sizes", "3000,30000",
               "--families", "grid,fem3", "--suffix", "_train"])

    ok, bad, missing = 0, [], []
    with open(os.path.join(ROOT, "instances", "GRAPH_SHA256.txt"), encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            digest, rel = line.split(None, 1)
            rel = rel.strip()
            p = os.path.join(out, *rel.split("/"))
            if not os.path.exists(p):
                missing.append(rel)
            elif graph_sha256(p) == digest:
                ok += 1
            else:
                bad.append(rel)
    print(f"\n{ok} files match GRAPH_SHA256.txt; {len(bad)} differ; {len(missing)} not built")
    for rel in bad:
        print("  DIFFERS:", rel)
    if missing:
        print("  not built (give --dromdp / --snap-raw to build them):",
              ", ".join(sorted({r.split('/')[0] + ('/' + r.split('/')[1] if r.startswith('clean') else '')
                                for r in missing})))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
