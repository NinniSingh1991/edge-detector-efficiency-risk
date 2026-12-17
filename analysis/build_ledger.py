"""E1+E2 results ledger: worst-case R with frame-bootstrap 95% CIs and paired contrasts.
R = 1 - survived/clean_hits (pooled over frames). Worst case = max over attacks, recomputed per resample.
Bootstrap: 2000 resamples of frames, stratified by workload when pooling; seed 20261208."""
import json, glob, os, sys, numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)) + "/../results"
B, SEED = 2000, 20261208
WL = ["coco", "kitti", "mot17", "visdrone"]; RES = ["high", "mid", "low"]

def load(det):
    D = {}
    pat = f"{ROOT}/e1/rcm3_*.jsonl" if det == "frcnn" else f"{ROOT}/e2/yolo_*.jsonl"
    for f in glob.glob(pat):
        for l in open(f):
            r = json.loads(l)
            if r.get("eps") != 0.004: continue
            if det == "frcnn":
                if r.get("attack") == "pgd6" or r.get("steps") == 6: att = "pgd6"
                elif r.get("steps") == 20: att = "identity20" if r.get("surrogate") in (None, "identity") else "diff20"
                else: continue
            else: att = r["attack"]
            pf = np.array(r["per_frame"])  # gt, clean_hits, survived
            D.setdefault((r["workload"], r["level"], r["res"]), {})[att] = pf
    return D

rng = np.random.default_rng(SEED)
IDX = {}
def idx(wl, n):
    if wl not in IDX: IDX[wl] = rng.integers(0, n, size=(B, n))
    return IDX[wl]

def stats(D, wls, level, res, attacks=None):
    """point E, worstR, per-attack R; bootstrap arrays of E, worstR."""
    gt = ch = 0; surv = {}; bE = 0; bG = 0; bC = 0; bS = {}
    for wl in wls:
        cell = D[(wl, level, res)]; atts = attacks or list(cell)
        pf0 = next(iter(cell.values()))
        n = len(pf0); I = idx(wl, n)
        gt += pf0[:, 0].sum(); ch += pf0[:, 1].sum()
        bG = bG + pf0[I, 0].sum(1); bC = bC + pf0[I, 1].sum(1)
        for a in atts:
            assert (cell[a][:, 1] == pf0[:, 1]).all(), (wl, level, res, a)
            surv[a] = surv.get(a, 0) + cell[a][:, 2].sum()
            bS[a] = bS.get(a, 0) + cell[a][I, 2].sum(1)
    Rs = {a: 1 - surv[a] / ch for a in surv}
    bR = np.max([1 - bS[a] / bC for a in bS], axis=0)
    return dict(E=1 - ch / gt, R=max(Rs.values()), Ra=Rs, bE=1 - bC / bG, bR=bR)

ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
def contrast(D, wls, a, b, res):
    sa, sb = stats(D, wls, a, res), stats(D, wls, b, res)
    d = sa["bR"] - sb["bR"]; dE = sa["bE"] - sb["bE"]
    return dict(dR=sa["R"] - sb["R"], dR_ci=ci(d), dE=sa["E"] - sb["E"], dE_ci=ci(dE))

out = {"cells": [], "contrasts": []}
for det in ["frcnn", "yolo"]:
    D = load(det)
    levels = sorted({k[1] for k in D}, key=lambda s: (s.startswith(("jpeg", "bit", "blur")), s.startswith("ft"), s))
    for wl in WL + ["pooled"]:
        wls = WL if wl == "pooled" else [wl]
        for lv in levels:
            for res in RES:
                s = stats(D, wls, lv, res)
                out["cells"].append(dict(det=det, wl=wl, level=lv, res=res, E=s["E"], E_ci=ci(s["bE"]),
                                         R=s["R"], R_ci=ci(s["bR"]), R_by_attack=s["Ra"]))
        pairs = [("pruned-50", "dense"), ("ft-dense", "dense")] + \
                [(l, "ft-dense") for l in levels if l.startswith("ft-pruned")] + \
                ([("pruned-75", "dense")] if "pruned-75" in levels else []) + \
                [(l, "dense") for l in levels if l.startswith(("jpeg", "bit", "blur"))]
        for a, b in pairs:
            for res in RES:
                c = contrast(D, wls, a, b, res)
                out["contrasts"].append(dict(det=det, wl=wl, a=a, b=b, res=res, **c))
        for lv in ["dense"]:
            for r2 in ["mid", "low"]:
                sa, sb = stats(D, wls, lv, r2), stats(D, wls, lv, "high")
                out["contrasts"].append(dict(det=det, wl=wl, a=f"{lv}@{r2}", b=f"{lv}@high", res=r2,
                    dR=sa["R"] - sb["R"], dR_ci=ci(sa["bR"] - sb["bR"]), dE=sa["E"] - sb["E"], dE_ci=ci(sa["bE"] - sb["bE"])))
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/ledger_e1e2.json", "w"), indent=1, default=float)
print(len(out["cells"]), "cells", len(out["contrasts"]), "contrasts")
