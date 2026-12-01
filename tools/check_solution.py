"""Independent DRDF checker (Python). Usage:

    python -I tools/check_solution.py <graph> <labeling>

Exit code 0 = feasible, 1 = not a DRDF, 2 = malformed input.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drdp_lib  # noqa: E402


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    g = drdp_lib.read_graph(sys.argv[1])
    f = drdp_lib.read_labeling(sys.argv[2])
    r = drdp_lib.check(g, f)
    print(json.dumps(r))
    if "error" in r:
        return 2
    return 0 if r["feasible"] else 1


if __name__ == "__main__":
    sys.exit(main())
