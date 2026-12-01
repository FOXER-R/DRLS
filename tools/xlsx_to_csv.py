"""Dump every sheet of an .xlsx workbook to CSV using only the standard library.

    python -I tools/xlsx_to_csv.py <workbook.xlsx> <out_dir>

Writes <out_dir>/<sheet name>.csv. Cells keep their stored value (formulas are not
evaluated; the cached result Excel saved is used when present).
"""
from __future__ import annotations

import csv
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "rel": "http://schemas.openxmlformats.org/package/2006/relationships"}


def col_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref).group(0)
    k = 0
    for ch in letters:
        k = k * 26 + (ord(ch) - 64)
    return k - 1


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    book, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(book) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = {r.get("Id"): r.get("Target") for r in rels.findall("rel:Relationship", NS)}
        for sheet in wb.find("m:sheets", NS):
            name = sheet.get("name")
            rid = sheet.get(f"{{{NS['r']}}}id")
            path = target[rid].lstrip("/")
            path = path if path.startswith("xl/") else "xl/" + path
            root = ET.fromstring(z.read(path))
            rows: list[list[str]] = []
            for row in root.iter(f"{{{NS['m']}}}row"):
                cells: dict[int, str] = {}
                for c in row.findall("m:c", NS):
                    t = c.get("t")
                    v = c.find("m:v", NS)
                    if t == "s" and v is not None:
                        val = shared[int(v.text)]
                    elif t == "inlineStr":
                        val = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
                    else:
                        val = v.text if v is not None else ""
                    cells[col_index(c.get("r"))] = val
                if cells:
                    width = max(cells) + 1
                    rows.append([cells.get(i, "") for i in range(width)])
            safe = re.sub(r"[^\w.-]+", "_", name)
            with open(os.path.join(out_dir, f"{safe}.csv"), "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows(rows)
            print(f"{name}: {len(rows)} rows -> {safe}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
