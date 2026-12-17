"""E4b analysis: is the INT8 Faster R-CNN gain gradient masking?
INT8 worst R = max over the E4 attacks (STE PGD-6, STE PGD-20, FP32 transfer) and the E4b attacks (STE PGD-100,
soft-rounding PGD-20, hybrid PGD-20); compared with the FP32 worst R (E1), paired by frame, high resolution.
Decision rule (fixed before the run): the INT8 gain is real only if the pooled dR CI still excludes 0.
Writes analysis/e4b_summary.json. Bootstrap 2000, stratified by workload, seed 20261213."""
import contextlib, glob, io, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import build_ledger as BL                   # noqa: E402
F = os.environ.get("FULL_OUT") or os.path.join(HERE, "..", "results")
B, rng = 2000, np.random.default_rng(20261213)
ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
WL = ["coco", "kitti", "mot17", "visdrone"]
T = BL.load("frcnn")


def rows(pat):
    out = {}
    for f in glob.glob(os.path.join(F, pat)):
        for l in open(f):
            r = json.loads(l)
            out[(r["level"], r["workload"], r["res"])] = r
    return out


E4, E4B = rows("e4/e4_int8_frcnn_*.jsonl"), rows("e4b/e4b_strong_frcnn_*.jsonl")
res, summary = "high", {"pooled": [], "cells": [], "checks": []}
for lv in ("dense", "ft-pruned-75"):
    for scope in WL + ["pooled"]:
        wls = WL if scope == "pooled" else [scope]
        M, W, diag = [], [], [0, 0, 0]
        for wi, w in enumerate(wls):
            a, b, t = E4[(lv, w, res)], E4B[(lv, w, res)], T[(w, lv, res)]
            same = all(p[1] == q[1] for p, q in zip(a["per_frame"], b["per_frame"]))
            if scope != "pooled":
                summary["checks"].append(dict(level=lv, wl=w, int8_clean_hits_identical=same))
            assert same and len(a["per_frame"]) == len(t["pgd6"]), (lv, w)
            for p, q, t6, t20 in zip(a["per_frame"], b["per_frame"], t["pgd6"], t["identity20"]):
                c = set(p[1])
                M.append([len(c)] + [len(set(p[i])) for i in (2, 3, 4)] + [len(set(q[i])) for i in (2, 3, 4)]
                         + [t6[1], t6[2], t20[2]])
                W.append(wi)
                diag[0] += len(q[5]); diag[1] += len(q[6])
        M, W = np.array(M, float), np.array(W)
        idx = np.concatenate([np.flatnonzero(W == i)[rng.integers(0, (W == i).sum(), ((W == i).sum(), B))]
                              for i in range(len(wls))], 0)
        S, Sb = M.sum(0), M[idx].sum(0)
        names = ["ste6", "ste20", "transfer20", "ste100", "soft20", "hybrid20"]
        R8 = {n: 1 - S[i + 1] / S[0] for i, n in enumerate(names)}
        w8_e4 = max(R8[n] for n in names[:3])
        w8 = max(R8.values())
        w32 = max(1 - S[8] / S[7], 1 - S[9] / S[7])
        b8 = np.max([1 - Sb[..., i] / Sb[..., 0] for i in range(1, 7)], 0)
        b32 = np.max([1 - Sb[..., 8] / Sb[..., 7], 1 - Sb[..., 9] / Sb[..., 7]], 0)
        cell = dict(level=lv, wl=scope, res=res, R_fp32_worst=round(w32, 4), R_int8_worst_e4=round(w8_e4, 4),
                    R_int8_worst_all=round(w8, 4), dR=round(w8 - w32, 4), dR_ci=ci(b8 - b32),
                    R_int8_by_attack={k: round(v, 4) for k, v in R8.items()},
                    strongest=max(R8, key=R8.get),
                    diag_first_input_float_R_ste20=round(1 - diag[1] / max(1, diag[0]), 4))
        (summary["pooled"] if scope == "pooled" else summary["cells"]).append(cell)
summary["gain_real"] = {c["level"]: bool(c["dR_ci"][1] < 0) for c in summary["pooled"]}
json.dump(summary, open(os.path.join(HERE, "e4b_summary.json"), "w"), indent=1)
for c in summary["pooled"] + summary["cells"]:
    print("%-12s %-8s fp32 %.3f | int8 worst E4 %.3f -> all %.3f (strongest %s) | dR %+.3f %s | first-input-float STE20 %.3f | %s" % (
        c["level"], c["wl"], c["R_fp32_worst"], c["R_int8_worst_e4"], c["R_int8_worst_all"], c["strongest"], c["dR"],
        c["dR_ci"], c["diag_first_input_float_R_ste20"], c["R_int8_by_attack"]))
print("INT8 clean hits identical E4 vs E4b in all cells:", all(c["int8_clean_hits_identical"] for c in summary["checks"]))
print("gain real (pooled CI excludes 0):", summary["gain_real"])
