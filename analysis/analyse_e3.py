"""E3 analysis: blur selection check and executed-attack validation (RQ4).
Reads results/e3; writes analysis/e3_summary.json and prints the tables.
Bootstrap: 2000 resamples of frames, seed 20261208 (paired where frames are shared)."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_ledger as BL                      # noqa: E402  (table loader; also rebuilds ledger_e1e2.json)
E3 = os.environ.get("E3_DIR") or os.path.join(HERE, "..", "results", "e3")
B, rng = 2000, np.random.default_rng(20261208)
ci = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
WL = ["coco", "kitti", "mot17", "visdrone"]
out = {}

# ------------------------------------------------------------------ blur check (shared hits)
rows = {}
for f in glob.glob(os.path.join(E3, "e3_blurids_*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        rows[(r["workload"], r["level"], r["res"], r["attack"])] = r
check, blur = [], {}
if rows:
    TY = BL.load("yolo")
    for (wl, lv, res, att), r in sorted(rows.items()):
        t = TY[(wl, lv, res)][att]
        check.append(dict(wl=wl, level=lv, res=res, attack=att, clean_e3=r["clean_hits"], clean_e2=int(t[:, 1].sum()),
                          R_e3=r["R"], R_e2=round(1 - t[:, 2].sum() / t[:, 1].sum(), 4)))
    out["blur_reproduction"] = check

    def counts(wls, res):
        """per frame: |S|, survivors in S for dense / blur per attack; also own-hit counts."""
        cols = []
        for wl in wls:
            d = {a: rows[(wl, "dense", res, a)]["per_frame"] for a in ("pgd6", "identity20")}
            b = {a: rows[(wl, "blur10", res, a)]["per_frame"] for a in ("pgd6", "identity20")}
            n = len(d["pgd6"])
            for i in range(n):
                S = set(d["pgd6"][i][1]) & set(b["pgd6"][i][1])
                cols.append([wl, len(S)] + [len(S & set(x[a][i][2])) for x in (d, b) for a in ("pgd6", "identity20")]
                            + [len(d["pgd6"][i][1]), len(b["pgd6"][i][1])]
                            + [len(x[a][i][2]) for x in (d, b) for a in ("pgd6", "identity20")])
        return cols

    for res in BL.RES:
        for scope in WL + ["pooled"]:
            wls = WL if scope == "pooled" else [scope]
            C = counts(wls, res)
            wl_of = np.array([c[0] for c in C])
            M = np.array([c[1:] for c in C], dtype=float)
            idx = np.concatenate([np.flatnonzero(wl_of == w)[rng.integers(0, (wl_of == w).sum(), ((wl_of == w).sum(), B))]
                                  for w in wls], 0)                        # (frames, B), stratified
            def worst(cols_s, n_col, Mx):
                return np.max([1 - Mx[..., c] / Mx[..., n_col] for c in cols_s], 0)
            Mb = M[idx]                                                     # frames x B x cols
            Sb = Mb.sum(0)
            S0 = M.sum(0)
            # shared: n=0, dense surv 1,2 ; blur surv 3,4 ; own: dense n 5, blur n 6, dense surv 7,8, blur surv 9,10
            rd_s, rb_s = worst([1, 2], 0, S0), worst([3, 4], 0, S0)
            bd_s, bb_s = worst([1, 2], 0, Sb), worst([3, 4], 0, Sb)
            rd_o, rb_o = worst([7, 8], 5, S0), worst([9, 10], 6, S0)
            bd_o, bb_o = worst([7, 8], 5, Sb), worst([9, 10], 6, Sb)
            blur[(scope, res)] = dict(shared_objects=int(S0[0]), dense_own_hits=int(S0[5]), blur_own_hits=int(S0[6]),
                                      R_dense_own=round(rd_o, 4), R_blur_own=round(rb_o, 4),
                                      dR_own=round(rb_o - rd_o, 4), dR_own_ci=ci(bb_o - bd_o),
                                      R_dense_shared=round(rd_s, 4), R_blur_shared=round(rb_s, 4),
                                      dR_shared=round(rb_s - rd_s, 4), dR_shared_ci=ci(bb_s - bd_s))
    out["blur_shared"] = {"%s|%s" % k: v for k, v in blur.items()}

# ------------------------------------------------------------------ RQ4 executed attacks
ex = [json.loads(open(f).readline()) for f in sorted(glob.glob(os.path.join(E3, "e3_exec_*.jsonl")))]
T = {"yolo": BL.load("yolo"), "frcnn": BL.load("frcnn")} if ex else {}


def boot_R(pf, surv_col=2, idx=None):
    pf = np.asarray(pf, dtype=float)
    I = rng.integers(0, len(pf), (B, len(pf))) if idx is None else idx
    return 1 - pf[I, surv_col].sum(1) / pf[I, 1].sum(1)


rq4 = []
for r in ex:
    pf = np.array([[p[0], len(p[1]), len(p[2]), len(p[3])] for p in r["per_frame"]], dtype=float)
    tab = T[r["det"]][(r["workload"], r["level"], r["res"])][r["attack"]]
    pred = 1 - tab[:, 2].sum() / tab[:, 1].sum()
    if r["split"] == "table":                    # same frames: paired bootstrap
        assert len(tab) == len(pf), (r["workload"], len(tab), len(pf))
        I = rng.integers(0, len(pf), (B, len(pf)))
        d = boot_R(pf, 2, I) - (1 - tab[I, 2].sum(1) / tab[I, 1].sum(1))
    else:
        d = boot_R(pf) - boot_R(tab)
    I = rng.integers(0, len(pf), (B, len(pf)))
    q = boot_R(pf, 2, I) - boot_R(pf, 3, I)       # effect of 8-bit rounding + PIL resize, paired
    rq4.append(dict(det=r["det"], level=r["level"], res=r["res"], attack=r["attack"], split=r["split"],
                    workload=r["workload"], frames=r["frames"], clean_hits=r["clean_hits"], E=r["E"],
                    R_realised=r["R"], R_realised_ci=ci(boot_R(pf)), R_predicted=round(float(pred), 4),
                    diff=round(r["R"] - float(pred), 4), diff_ci=ci(d),
                    agree=bool(ci(d)[0] <= 0 <= ci(d)[1] or abs(r["R"] - pred) <= 0.03),
                    R_float=r["R_float"], rounding_effect=round(r["R"] - r["R_float"], 4), rounding_ci=ci(q),
                    linf_255_max=r["linf_255_max"], attack_ms=r["attack_ms_median"], pipeline_ms=r["pipeline_ms_median"]))
out["rq4"] = rq4
json.dump(out, open(os.path.join(HERE, "e3_summary.json"), "w"), indent=1, default=float)

for c in check:
    flag = "" if c["clean_e3"] == c["clean_e2"] and abs(c["R_e3"] - c["R_e2"]) <= 0.01 else "  <-- differs"
    if flag:
        print("repro", c, flag)
print("blur reproduction: %d cells, %d differ" % (len(check), sum(
    1 for c in check if not (c["clean_e3"] == c["clean_e2"] and abs(c["R_e3"] - c["R_e2"]) <= 0.01))))
for k, v in blur.items():
    if k[0] == "pooled" or True:
        print("blur", k, "own dR %+.3f %s | shared n=%d dR %+.3f %s" % (v["dR_own"], v["dR_own_ci"], v["shared_objects"],
                                                                       v["dR_shared"], v["dR_shared_ci"]))
for x in rq4:
    print("%-7s %-8s %-5s %-12s %-4s %-10s pred %.3f real %.3f diff %+.3f %s %s | round %+.3f linf %s | att %s ms pipe %s ms" % (
        x["split"], x["workload"], x["det"], x["level"], x["res"], x["attack"], x["R_predicted"], x["R_realised"],
        x["diff"], x["diff_ci"], "OK" if x["agree"] else "NO", x["rounding_effect"], x["linf_255_max"],
        x["attack_ms"], x["pipeline_ms"]))
