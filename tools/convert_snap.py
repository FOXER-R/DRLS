"""Convert downloaded SNAP edge lists (.txt.gz) into clean MatrixMarket files.

    python -I tools/convert_snap.py RAW_DIR OUT_DIR [--converter build/drdp_convert.exe]

Each .txt.gz is decompressed to a temporary file (deleted afterwards) and passed to
drdp_convert, which drops self-loops and duplicate edges, makes directed inputs undirected
and renumbers the vertices that appear in some edge as 1..n (SNAP ids are not contiguous).
Writes OUT_DIR/<name>.mtx and appends one JSON line per graph to OUT_DIR/convert_log.jsonl.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--converter", default=os.path.join(HERE, "..", "build", "drdp_convert.exe"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    log = open(os.path.join(a.out_dir, "convert_log.jsonl"), "a", encoding="utf-8")
    for nm in sorted(os.listdir(a.raw_dir)):
        if not nm.endswith(".txt.gz"):
            continue
        base = nm[:-len(".txt.gz")]
        out = os.path.join(a.out_dir, base + ".mtx")
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            with gzip.open(os.path.join(a.raw_dir, nm), "rb") as src:
                shutil.copyfileobj(src, tmp, length=1 << 20)
            tmp_path = tmp.name
        try:
            p = subprocess.run([a.converter, tmp_path, out, "--comment",
                                f"source: SNAP https://snap.stanford.edu/data/ file {nm}"],
                               capture_output=True, text=True)
        finally:
            os.remove(tmp_path)
        if p.returncode != 0:
            print(f"{nm}: FAILED {p.stderr.strip()}")
            continue
        rec = json.loads(p.stdout.strip().splitlines()[-1])
        rec["in"] = nm
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"{base}: n={rec['n']} m={rec['m']} max_deg={rec['max_degree']} "
              f"(raw {rec['raw_entries']}, loops {rec['self_loops']}, duplicates {rec['duplicates']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
