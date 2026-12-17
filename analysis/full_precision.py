"""Full-precision versions of the E3, E4 and E4b summaries.

analyse_e3.py, analyse_e4.py and analyse_e4b.py round their outputs to four decimals. This script runs the same
three scripts unchanged except that round() returns its argument, and writes e3_summary_full.json,
e4_summary_full.json and e4b_summary_full.json next to them. Bootstrap seeds and resamples are those of the
scripts themselves. audit/audit_ledger.py reads the full-precision files.
Run: python analysis/full_precision.py"""
import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

for name in ("analyse_e3", "analyse_e4", "analyse_e4b"):
    path = os.path.join(HERE, name + ".py")
    src = open(path, encoding="utf8").read().replace('_summary.json"', '_summary_full.json"')
    g = {"__file__": path, "__name__": "__main__", "round": lambda x, n=None: x}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, path, "exec"), g)
    print("wrote", name.replace("analyse_", "") + "_summary_full.json")
