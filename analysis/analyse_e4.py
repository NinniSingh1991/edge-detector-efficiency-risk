"""E4 analysis: INT8 (W8A8) worst-case R against the FP32 worst-case R of the same level (E1/E2), paired by frame.
Reads results/e4; writes analysis/e4_summary.json. Bootstrap 2000, stratified by workload, seed 20261210."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_ledger as BL                       # noqa: E402
E4 = os.environ.get("E4_DIR") or os.path.join(HERE, "..", "results", "e4")
B, rng = 2000, np.random.default_rng(20261210)
ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
WL = ["coco", "kitti", "mot17", "visdrone"]
rows = {}
for f in glob.glob(os.path.join(E4, "e4_int8_*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        rows[(r["det"], r["level"], r["workload"], r["res"])] = r
T = {d: BL.load(d) for d in ("frcnn", "yolo")}
out = {"cells": [], "pooled": []}


def mats(det, lv, res, wls):
    """per frame: int8 [clean, s6, s20, str], fp32 table [clean, s_pgd6, s_id20], workload index."""
    M8, M32, W = [], [], []
    for wi, w in enumerate(wls):
        r = rows[(det, lv, w, res)]
        t = T[det][(w, lv, res)]
        pf = r["per_frame"]
        assert len(pf) == len(t["pgd6"]) and all(p[0] == g for p, g in zip(pf, t["pgd6"][:, 0])), (det, lv, w, res)
        M8 += [[len(p[1]), len(p[2]), len(p[3]), len(p[4])] for p in pf]
        M32 += [[a, b, c] for a, b, c in zip(t["pgd6"][:, 1], t["pgd6"][:, 2], t["identity20"][:, 2])]
        W += [wi] * len(pf)
    return np.array(M8, float), np.array(M32, float), np.array(W)


def worst(S, cols, n):
    return np.max([1 - S[..., c] / S[..., n] for c in cols], 0)


for det in ("frcnn", "yolo"):
    for lv in ("dense", "ft-pruned-75"):
        for res in BL.RES:
            for scope in WL + ["pooled"]:
                wls = WL if scope == "pooled" else [scope]
                if any((det, lv, w, res) not in rows for w in wls):
                    continue
                M8, M32, W = mats(det, lv, res, wls)
                gt = sum(rows[(det, lv, w, res)]["gt"] for w in wls)
                idx = np.concatenate([np.flatnonzero(W == i)[rng.integers(0, (W == i).sum(), ((W == i).sum(), B))]
                                      for i in range(len(wls))], 0)
                s8, s32 = M8.sum(0), M32.sum(0)
                b8, b32 = M8[idx].sum(0), M32[idx].sum(0)
                r8, r32 = worst(s8, [1, 2, 3], 0), worst(s32, [1, 2], 0)
                d = worst(b8, [1, 2, 3], 0) - worst(b32, [1, 2], 0)
                e8, e32 = 1 - s8[0] / gt, 1 - s32[0] / gt
                cell = dict(det=det, level=lv, res=res, wl=scope, E_int8=round(e8, 4), E_fp32=round(e32, 4),
                            dE=round(e8 - e32, 4), R_int8_worst=round(float(r8), 4), R_fp32_worst=round(float(r32), 4),
                            dR=round(float(r8 - r32), 4), dR_ci=ci(d),
                            R_int8_by_attack={k: round(1 - s8[i] / s8[0], 4) for k, i in (("ste6", 1), ("ste20", 2), ("transfer20", 3))})
                (out["pooled"] if scope == "pooled" else out["cells"]).append(cell)
json.dump(out, open(os.path.join(HERE, "e4_summary.json"), "w"), indent=1, default=float)
for c in out["pooled"]:
    print("%-5s %-12s %-4s E %.3f->%.3f (dE %+.3f) | worst R fp32 %.3f int8 %.3f dR %+.3f %s | int8 by attack %s" % (
        c["det"], c["level"], c["res"], c["E_fp32"], c["E_int8"], c["dE"], c["R_fp32_worst"], c["R_int8_worst"], c["dR"],
        c["dR_ci"], c["R_int8_by_attack"]))
for det in ("frcnn", "yolo"):
    for lv in ("dense", "ft-pruned-75"):
        cs = [c for c in out["cells"] if c["det"] == det and c["level"] == lv]
        print(det, lv, "cells up/down/ns: %d/%d/%d" % (sum(c["dR_ci"][0] > 0 for c in cs), sum(c["dR_ci"][1] < 0 for c in cs),
                                                        sum(c["dR_ci"][0] <= 0 <= c["dR_ci"][1] for c in cs)))
fp = [(k, r["fp32_R_pgd20"], round(1 - T[k[0]][(k[2], k[1], k[3])]["identity20"][:, 2].sum() / T[k[0]][(k[2], k[1], k[3])]["identity20"][:, 1].sum(), 4))
      for k, r in rows.items()]
print("FP32 check (E4 transfer source vs E1/E2 identity20), max |diff|:", max(abs(a - b) for _, a, b in fp) if fp else None)
