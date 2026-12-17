"""E4c analysis: INT8 against FP32 at equal attack strength (Faster R-CNN, high resolution).

FP32 worst R = max over PGD-6, PGD-20 (E1) and PGD-100 (E4c).
INT8 worst R = max over STE PGD-6, STE PGD-20, FP32 transfer (E4) and STE PGD-100, soft rounding, hybrid (E4b).
Also the step-matched pair: INT8 STE PGD-100 against FP32 PGD-100.
Decision rule (fixed before the E4c results were seen, 16 Dec 2026): INT8 is called riskier than FP32 only if the
pooled dR interval against the FP32 worst case that includes PGD-100 lies above zero; it is called protective only if
the interval lies below zero; otherwise no difference is claimed.
Writes analysis/e4c_summary_full.json (full precision; the paper rounds once). Bootstrap 2000, stratified by workload,
paired by frame, seed 20261216."""
import contextlib, glob, io, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import build_ledger as BL                   # noqa: E402
F = os.environ.get("FULL_OUT") or os.path.join(HERE, "..", "results")
B, rng = 2000, np.random.default_rng(20261216)
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
WL = ["coco", "kitti", "mot17", "visdrone"]
T = BL.load("frcnn")


def rows(pat):
    out = {}
    for f in glob.glob(os.path.join(F, pat)):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                out[(r["level"], r["workload"], r["res"])] = r
    return out


E4, E4B, E4C = (rows("e4/e4_int8_frcnn_*.jsonl"), rows("e4b/e4b_strong_frcnn_*.jsonl"),
                rows("e4c/e4c_fp32pgd100_frcnn_*.jsonl"))
res, out = "high", {"pooled": [], "cells": [], "checks": []}
for lv in ("dense", "ft-pruned-75"):
    for scope in WL + ["pooled"]:
        wls = WL if scope == "pooled" else [scope]
        M, W, ms = [], [], []
        for wi, w in enumerate(wls):
            a, b, c, t = E4[(lv, w, res)], E4B[(lv, w, res)], E4C[(lv, w, res)], T[(w, lv, res)]
            assert len(a["per_frame"]) == len(b["per_frame"]) == len(c["per_frame"]) == len(t["pgd6"]), (lv, w)
            same32 = all(len(cp[1]) == t6[1] for cp, t6 in zip(c["per_frame"], t["pgd6"]))
            if scope != "pooled":
                out["checks"].append(dict(level=lv, wl=w, fp32_clean_hits_match_E1=same32,
                                          attack_ms_median=c.get("attack_ms_median")))
            assert same32, ("FP32 clean hits differ from E1", lv, w)
            for p, q, cp, t6, t20 in zip(a["per_frame"], b["per_frame"], c["per_frame"], t["pgd6"], t["identity20"]):
                M.append([len(p[1])] + [len(set(p[i])) for i in (2, 3, 4)] + [len(set(q[i])) for i in (2, 3, 4)]
                         + [t6[1], t6[2], t20[2], len(cp[2])])
                W.append(wi)
        M, W = np.array(M, float), np.array(W)
        idx = np.concatenate([np.flatnonzero(W == i)[rng.integers(0, (W == i).sum(), ((W == i).sum(), B))]
                              for i in range(len(wls))], 0)
        S, Sb = M.sum(0), M[idx].sum(0)
        r8 = lambda X, i: 1 - X[..., i] / X[..., 0]
        r32 = lambda X, i: 1 - X[..., i] / X[..., 7]
        names8 = ["ste6", "ste20", "transfer20", "ste100", "soft20", "hybrid20"]
        R8 = {n: float(r8(S, i + 1)) for i, n in enumerate(names8)}
        R32 = {"pgd6": float(r32(S, 8)), "pgd20": float(r32(S, 9)), "pgd100": float(r32(S, 10))}
        w8, w32_old, w32 = max(R8.values()), max(R32["pgd6"], R32["pgd20"]), max(R32.values())
        b8 = np.max([r8(Sb, i) for i in range(1, 7)], 0)
        b32 = np.max([r32(Sb, i) for i in (8, 9, 10)], 0)
        cell = dict(level=lv, wl=scope, res=res, R_fp32_by_attack=R32, R_int8_by_attack=R8,
                    R_fp32_worst_20=w32_old, R_fp32_worst_100=w32, R_int8_worst=w8,
                    dR=w8 - w32, dR_ci=ci(b8 - b32),
                    dR_step_matched=R8["ste100"] - R32["pgd100"], dR_step_matched_ci=ci(r8(Sb, 4) - r32(Sb, 10)),
                    fp32_pgd100_gain=R32["pgd100"] - w32_old, fp32_pgd100_gain_ci=ci(r32(Sb, 10) - np.max([r32(Sb, 8), r32(Sb, 9)], 0)))
        # protocol ablation of the INT8 comparison (same resamples): remove one side's strong attacks, or both
        b8_e4 = np.max([r8(Sb, i) for i in (1, 2, 3)], 0)
        b32_20 = np.max([r32(Sb, 8), r32(Sb, 9)], 0)
        w8_e4 = max(R8[n] for n in names8[:3])
        cell["ablation"] = {
            "int8_strong_removed": dict(dR=w8_e4 - w32, dR_ci=ci(b8_e4 - b32)),
            "fp32_pgd100_removed": dict(dR=w8 - w32_old, dR_ci=ci(b8 - b32_20)),
            "both_removed_20_step": dict(dR=w8_e4 - w32_old, dR_ci=ci(b8_e4 - b32_20)),
        }
        (out["pooled"] if scope == "pooled" else out["cells"]).append(cell)
for c in out["pooled"]:
    lo, hi = c["dR_ci"]
    c["verdict"] = "int8 riskier" if lo > 0 else ("int8 protective" if hi < 0 else "no difference")
json.dump(out, open(os.path.join(HERE, "e4c_summary_full.json"), "w"), indent=1)
for c in out["pooled"] + out["cells"]:
    print("%-12s %-8s FP32 R6 %.3f R20 %.3f R100 %.3f | INT8 worst %.3f (STE100 %.3f) | dR %+.4f [%+.4f, %+.4f] | "
          "step-matched %+.4f [%+.4f, %+.4f] | %s" % (
              c["level"], c["wl"], c["R_fp32_by_attack"]["pgd6"], c["R_fp32_by_attack"]["pgd20"], c["R_fp32_by_attack"]["pgd100"],
              c["R_int8_worst"], c["R_int8_by_attack"]["ste100"], c["dR"], *c["dR_ci"], c["dR_step_matched"],
              *c["dR_step_matched_ci"], c.get("verdict", "")))
for c in out["pooled"]:
    print(c["level"], "ablation", {k: "%+.4f [%+.4f, %+.4f]" % (v["dR"], *v["dR_ci"]) for k, v in c["ablation"].items()})
print("FP32 clean hits match E1 in all cells:", all(x["fp32_clean_hits_match_E1"] for x in out["checks"]))
