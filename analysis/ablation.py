"""Protocol ablation (no new GPU runs).

Each row removes one component of the measurement protocol and recomputes the pooled, high-resolution
contrast from the frozen raw per-frame results. Full-protocol values come from the same code, so the
two columns are directly comparable. Components:
  A1 differentiable surrogate removed: front ends attacked with PGD-6 and identity-BPDA PGD-20 only.
  A2 PGD-20 removed: every configuration attacked with PGD-6 only.
  A3 fine-tuning removed: pruned-50 vs dense instead of ft-pruned-50 vs ft-dense (both already in the ledger).
  A4 INT8 attack reduced: STE PGD-20 only, or FP32 transfer only, instead of the worst of six attacks.
Bootstrap: 2,000 frame resamples, stratified by workload, paired across the two arms; seed 20261215.
Writes analysis/ablation.json (full precision)."""
import contextlib, glob, io, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import build_ledger as BL                   # noqa: E402
F = os.path.join(HERE, "..", "results")
WL, B = ["coco", "kitti", "mot17", "visdrone"], 2000
rng = np.random.default_rng(20261215)
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
D = {d: BL.load(d) for d in ("frcnn", "yolo")}
IDX = {w: rng.integers(0, 200, size=(B, 200)) for w in WL}


def arm(det, level, res, attacks):
    """Pooled worst-case R over the given attacks, point value and bootstrap array."""
    C = S = 0; bC = 0; bS = {}
    for w in WL:
        cell = D[det][(w, level, res)]
        pf0 = cell[attacks[0]]; assert len(pf0) == 200
        C += pf0[:, 1].sum(); bC = bC + pf0[IDX[w], 1].sum(1)
        for a in attacks:
            assert (cell[a][:, 1] == pf0[:, 1]).all()
            bS[a] = bS.get(a, 0) + cell[a][IDX[w], 2].sum(1)
    R = max(1 - sum(D[det][(w, level, res)][a][:, 2].sum() for w in WL) / C for a in attacks)
    return float(R), np.max([1 - bS[a] / bC for a in attacks], 0)


def full_attacks(det, level, res):
    return sorted(D[det][("coco", level, res)])


def contrast(det, a, b, res, attacks=None):
    ra, ba = arm(det, a, res, attacks or full_attacks(det, a, res))
    rb, bb = arm(det, b, res, attacks or full_attacks(det, b, res))
    return dict(Ra=ra, Rb=rb, dR=ra - rb, dR_ci=ci(ba - bb))


out = {"rows": []}
def row(comp, det, a, b, res, ablated_attacks, note=""):
    full = contrast(det, a, b, res)
    abl = contrast(det, a, b, res, ablated_attacks)
    out["rows"].append(dict(component=comp, det=det, a=a, b=b, res=res, note=note,
                            full=full, ablated=abl))


# A1: differentiable surrogate removed (identity BPDA only), front ends vs dense
for lv in ("jpeg30", "jpeg50", "bit3"):
    row("A1 surrogate removed", "yolo", lv, "dense", "high", ["pgd6", "identity20"])
# A2: PGD-20 removed (PGD-6 only)
for det, a, b in [("frcnn", "pruned-50", "dense"), ("frcnn", "ft-pruned-75", "ft-dense"), ("yolo", "pruned-50", "dense"),
                  ("yolo", "ft-pruned-75", "ft-dense"), ("yolo", "blur10", "dense"), ("yolo", "jpeg30", "dense")]:
    row("A2 PGD-20 removed", det, a, b, "high", ["pgd6"])
# A2 also for the resolution contrast (dense low vs dense high), done by hand: levels equal, resolutions differ
for det in ("frcnn", "yolo"):
    fa, fba = arm(det, "dense", "low", full_attacks(det, "dense", "low")); fb, fbb = arm(det, "dense", "high", full_attacks(det, "dense", "high"))
    aa, aba = arm(det, "dense", "low", ["pgd6"]); ab, abb = arm(det, "dense", "high", ["pgd6"])
    out["rows"].append(dict(component="A2 PGD-20 removed", det=det, a="dense@low", b="dense@high", res="low", note="",
                            full=dict(Ra=fa, Rb=fb, dR=fa - fb, dR_ci=ci(fba - fbb)),
                            ablated=dict(Ra=aa, Rb=ab, dR=aa - ab, dR_ci=ci(aba - abb))))

# A4: INT8 Faster R-CNN, reduced attack sets against the FP32 worst case (E1), high resolution
def rows_of(pat):
    o = {}
    for f in glob.glob(os.path.join(F, pat)):
        for l in open(f):
            r = json.loads(l); o[(r["level"], r["workload"])] = r
    return o
E4 = {}
for f in glob.glob(os.path.join(F, "e4/e4_int8_frcnn_*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r["res"] == "high":
            E4[(r["level"], r["workload"])] = r
E4B = rows_of("e4b/e4b_strong_frcnn_*.jsonl")
COLS = {"ste6": ("e4", 2), "ste20": ("e4", 3), "transfer20": ("e4", 4), "ste100": ("e4b", 2), "soft20": ("e4b", 3), "hybrid20": ("e4b", 4)}
def int8_arm(lv, attacks):
    C = 0; bC = 0; S = {a: 0 for a in attacks}; bS = {a: 0 for a in attacks}
    for w in WL:
        e4 = E4[(lv, w)]
        e4b = E4B[(lv, w)]
        c = np.array([len(p[1]) for p in e4["per_frame"]]); C += c.sum(); bC = bC + c[IDX[w]].sum(1)
        for a in attacks:
            src, i = COLS[a]; pf = (e4 if src == "e4" else e4b)["per_frame"]
            s = np.array([len(p[i]) for p in pf]); S[a] += s.sum(); bS[a] = bS[a] + s[IDX[w]].sum(1)
    return float(max(1 - S[a] / C for a in attacks)), np.max([1 - bS[a] / bC for a in attacks], 0)
for lv in ("dense", "ft-pruned-75"):
    r32, b32 = arm("frcnn", lv, "high", full_attacks("frcnn", lv, "high"))
    rf, bf = int8_arm(lv, list(COLS))
    full = dict(Ra=rf, Rb=r32, dR=rf - r32, dR_ci=ci(bf - b32))
    for name, atts in (("A4 INT8: STE PGD-20 only", ["ste20"]), ("A4 INT8: FP32 transfer only", ["transfer20"])):
        ra, ba = int8_arm(lv, atts)
        out["rows"].append(dict(component=name, det="frcnn", a=lv + "@int8", b=lv + "@fp32", res="high", note="",
                                full=full, ablated=dict(Ra=ra, Rb=r32, dR=ra - r32, dR_ci=ci(ba - b32))))

json.dump(out, open(os.path.join(HERE, "ablation.json"), "w"), indent=1)
for r in out["rows"]:
    f, a = r["full"], r["ablated"]
    print("%-28s %-5s %-22s full dR %+.4f [%+.4f, %+.4f] (R %.4f vs %.4f) | ablated dR %+.4f [%+.4f, %+.4f] (R %.4f vs %.4f)" % (
        r["component"], r["det"], r["a"] + "-" + r["b"], f["dR"], *f["dR_ci"], f["Ra"], f["Rb"], a["dR"], *a["dR_ci"], a["Ra"], a["Rb"]))
