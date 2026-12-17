"""Independent audit of the reported results: recomputes every point value from the raw jsonl files with fresh code
(no import of build_ledger / analyse_e3) and checks CI-based statements against the saved json."""
import json, glob, os, sys, math, collections
H = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(H, "..", "results"); L = os.path.join(H, "..", "analysis")
fails = []
def chk(name, got, want, tol=0.0005 + 1e-9):  # half a printed digit; exact ties round away from zero
    ok = (got == want) if isinstance(want, (str, bool)) or (isinstance(want, int) and isinstance(got, int)) else abs(got - want) <= tol
    print(("OK  " if ok else "FAIL"), name, "got", round(got, 4) if isinstance(got, float) else got, "ledger", want)
    if not ok: fails.append(name)

# ---- raw tables: (det, wl, level, res) -> {attack: (gt, clean, surv)}
T = collections.defaultdict(dict)
for f in glob.glob(F + "/e1/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["eps"] != 0.004: continue
        a = "pgd6" if r["steps"] == 6 else ("identity20" if r.get("surrogate", "identity") == "identity" else "diff20")
        k = ("frcnn", r["workload"], r["level"], r["res"]); assert a not in T[k], (k, a); T[k][a] = (r["gt"], r["clean_hits"], r["survived"])
for f in glob.glob(F + "/e2/*.jsonl"):
    for l in open(f):
        r = json.loads(l); k = ("yolo", r["workload"], r["level"], r["res"]); assert r["attack"] not in T[k]; T[k][r["attack"]] = (r["gt"], r["clean_hits"], r["survived"])
# consistency of clean hits across attacks
for k, v in T.items():
    assert len({x[1] for x in v.values()}) == 1 and len({x[0] for x in v.values()}) == 1, k
WL = ["coco", "kitti", "mot17", "visdrone"]
def pooled(det, lv, res, wls=WL):
    g = sum(T[(det, w, lv, res)]["pgd6"][0] for w in wls); c = sum(T[(det, w, lv, res)]["pgd6"][1] for w in wls)
    Ra = {a: 1 - sum(T[(det, w, lv, res)][a][2] for w in wls) / c for a in T[(det, "coco", lv, res)]}
    return 1 - c / g, max(Ra.values()), Ra
J = json.load(open(L + "/ledger_e1e2.json"))
def con(det, a, b, res, wl="pooled"):
    return next(c for c in J["contrasts"] if c["det"] == det and c["a"] == a and c["b"] == b and c["res"] == res and c["wl"] == wl)
def counts(det, a, b):
    s = [c for c in J["contrasts"] if c["det"] == det and c["a"] == a and c["b"] == b and c["wl"] != "pooled" and not math.isnan(c["dR"])]
    return "%d/%d/%d" % (sum(c["dR_ci"][0] > 0 for c in s), sum(c["dR_ci"][1] < 0 for c in s), sum(c["dR_ci"][0] <= 0 <= c["dR_ci"][1] for c in s))

RQ1 = [("frcnn", "pruned-50", "dense", .021, (.012, .032), .008, "5/0/7"), ("frcnn", "ft-dense", "dense", -.010, (-.024, .004), .005, "1/3/8"),
       ("frcnn", "ft-pruned-50", "ft-dense", .006, (-.005, .016), -.004, "1/0/11"), ("frcnn", "ft-pruned-75", "ft-dense", .002, (-.010, .013), -.003, "1/1/10"),
       ("frcnn", "ft-pruned-82", "ft-dense", .011, (-.001, .024), .007, "1/0/11"), ("yolo", "pruned-50", "dense", .096, (.080, .112), .088, "12/0/0"),
       ("yolo", "ft-dense", "dense", -.033, (-.047, -.019), -.012, "0/7/5"), ("yolo", "ft-pruned-50", "ft-dense", -.008, (-.022, .007), -.011, "0/1/11"),
       ("yolo", "ft-pruned-75", "ft-dense", .031, (.015, .046), -.002, "5/0/7")]
for det, a, b, dR, cl, dE, cnt in RQ1:
    Ea, Ra, _ = pooled(det, a, "high"); Eb, Rb, _ = pooled(det, b, "high"); c = con(det, a, b, "high")
    chk(f"RQ1 {det} {a}-{b} dR", Ra - Rb, dR); chk(f"RQ1 {det} {a}-{b} dE", Ea - Eb, dE)
    chk(f"RQ1 {det} {a}-{b} CIlo", c["dR_ci"][0], cl[0]); chk(f"RQ1 {det} {a}-{b} CIhi", c["dR_ci"][1], cl[1]); chk(f"RQ1 {det} {a}-{b} counts", counts(det, a, b), cnt)
chk("RQ1 yolo pruned-75 E pooled high", pooled("yolo", "pruned-75", "high")[0], 0.999)
chk("RQ1 yolo pruned-75 no clean hits kitti+visdrone", all(T[("yolo", w, "pruned-75", r)]["pgd6"][1] == 0 for w in ("kitti", "visdrone") for r in ("high", "mid", "low")), True)
for det, r2, dR, cl, dE in [("frcnn", "low", -.121, (-.149, -.094), .170), ("frcnn", "mid", -.033, (-.052, -.015), .092),
                            ("yolo", "low", -.012, (-.034, .010), .186), ("yolo", "mid", -.016, (-.034, .002), .085)]:
    Ea, Ra, _ = pooled(det, "dense", r2); Eb, Rb, _ = pooled(det, "dense", "high"); c = con(det, "dense@" + r2, "dense@high", r2)
    chk(f"RQ2 {det} {r2}-high dR", Ra - Rb, dR); chk(f"RQ2 {det} dE", Ea - Eb, dE); chk(f"RQ2 {det} {r2} CIlo", c["dR_ci"][0], cl[0]); chk(f"RQ2 {det} {r2} CIhi", c["dR_ci"][1], cl[1])
RQ3 = {"dense": (.514, .556, .656, None, .656), "jpeg50": (.561, .319, .377, .652, .652), "jpeg30": (.605, .266, .306, .651, .651),
       "bit3": (.593, .572, .658, .658, .658), "blur10": (.547, .470, .549, None, .549)}
Ed = pooled("yolo", "dense", "high")[0]
for lv, (E, p6, i20, d20, w) in RQ3.items():
    e, wr, Ra = pooled("yolo", lv, "high")
    chk(f"RQ3 {lv} E", e, E); chk(f"RQ3 {lv} pgd6", Ra["pgd6"], p6); chk(f"RQ3 {lv} id20", Ra["identity20"], i20); chk(f"RQ3 {lv} worst", wr, w)
    if d20: chk(f"RQ3 {lv} diff20", Ra["diff20"], d20)
for lv, dR, cl, dE in [("jpeg50", -.004, (-.019, .012), .047), ("jpeg30", -.005, (-.024, .012), .091), ("bit3", .002, (-.017, .021), .079), ("blur10", -.107, (-.124, -.091), .033)]:
    c = con("yolo", lv, "dense", "high"); chk(f"RQ3 {lv} dR", pooled("yolo", lv, "high")[1] - pooled("yolo", "dense", "high")[1], dR)
    chk(f"RQ3 {lv} CIlo", c["dR_ci"][0], cl[0]); chk(f"RQ3 {lv} CIhi", c["dR_ci"][1], cl[1]); chk(f"RQ3 {lv} dE", pooled("yolo", lv, "high")[0] - Ed, dE)
# bit3: identity vs diff per workload (sanity: not a copy)
print("bit3 identity20 vs diff20 survivors per wl/res:", [(w, r, T[("yolo", w, "bit3", r)]["identity20"][2], T[("yolo", w, "bit3", r)]["diff20"][2]) for w in WL for r in ("high",)])

# ---- E3 blur, from raw ids
def s_own(res):
    out = []
    for lv in ("blur10", "dense"):
        c = sum(len(p[1]) for w in WL for p in BI[(w, lv, res, "pgd6")]["per_frame"])
        out.append(max(1 - sum(len(p[2]) for w in WL for p in BI[(w, lv, res, a)]["per_frame"]) / c for a in ("pgd6", "identity20")))
    return out[0] - out[1]
BI = {}
for f in glob.glob(F + "/e3/e3_blurids_*.jsonl"):
    for l in open(f):
        r = json.loads(l); BI[(r["workload"], r["level"], r["res"], r["attack"])] = r
rep = sum(1 for (w, lv, res, a), r in BI.items() if r["clean_hits"] == T[("yolo", w, lv, res)][a][1] and r["survived"] == T[("yolo", w, lv, res)][a][2])
chk("E3 blur reproduction exact cells", rep, 30)
chk("E3 blur clean hits identical", sum(1 for (w, lv, res, a), r in BI.items() if r["clean_hits"] == T[("yolo", w, lv, res)][a][1]), 48)
chk("E3 blur max |dR| vs E2", max(abs(r["R"] - (1 - T[("yolo", w, lv, res)][a][2] / T[("yolo", w, lv, res)][a][1])) for (w, lv, res, a), r in BI.items()), 0.005, 0.0006)
S = json.load(open(L + "/e3_summary_full.json"))
for res, own, own_ci, n, sh, sh_ci in [("high", -.107, (-.124, -.091), 4492, -.088, (-.104, -.071)), ("mid", -.105, (-.120, -.089), 3592, -.068, (-.083, -.053)),
                                       ("low", -.090, (-.108, -.072), 2602, -.040, (-.058, -.022))]:
    nS = 0; sv = {x: {a: 0 for a in ("pgd6", "identity20")} for x in ("dense", "blur10")}
    for w in WL:
        for i in range(len(BI[(w, "dense", res, "pgd6")]["per_frame"])):
            Sset = set(BI[(w, "dense", res, "pgd6")]["per_frame"][i][1]) & set(BI[(w, "blur10", res, "pgd6")]["per_frame"][i][1]); nS += len(Sset)
            for x in sv:
                for a in sv[x]: sv[x][a] += len(Sset & set(BI[(w, x, res, a)]["per_frame"][i][2]))
    dsh = max(1 - v / nS for v in sv["blur10"].values()) - max(1 - v / nS for v in sv["dense"].values())
    chk(f"E3 blur {res} shared n", nS, n); chk(f"E3 blur {res} shared dR", dsh, sh)
    chk(f"E3 blur {res} own dR (E3 rerun)", s_own(res), own)
    s = S["blur_shared"]["pooled|" + res]; chk(f"E3 blur {res} shared CIlo", s["dR_shared_ci"][0], sh_ci[0]); chk(f"E3 blur {res} shared CIhi", s["dR_shared_ci"][1], sh_ci[1])
    chk(f"E3 blur {res} own CIlo", s["dR_own_ci"][0], own_ci[0]); chk(f"E3 blur {res} own CIhi", s["dR_own_ci"][1], own_ci[1])
sig = [k for k, v in S["blur_shared"].items() if not k.startswith("pooled") and v["dR_shared_ci"][1] < 0]
chk("E3 blur shared significant cells", len(sig), 9)
print("   not significant:", sorted(k for k, v in S["blur_shared"].items() if not k.startswith("pooled") and not v["dR_shared_ci"][1] < 0))

# ---- E3 RQ4 from raw
EX = [json.loads(open(f).readline()) for f in glob.glob(F + "/e3/e3_exec_*.jsonl")]
held = [r for r in EX if r["split"] == "heldout"]
chk("RQ4 held-out cells", len(held), 32)
chk("RQ4 held-out frames all 500", all(r["frames"] == 500 for r in held), True)
sys.path.insert(0, os.environ.get("ARGUS_SRC") or os.path.join(H, "..", "..", "ARGUS-edge-video-analytics", "src"))
import measure_rcm3 as R3
table_ids = {r["id"] for r in R3.coco_frames(200)[0]}
ids = set(held[0]["frame_ids"]); chk("RQ4 held-out disjoint from table frames", len(ids & table_ids) == 0 and len(ids) == 500, True)
chk("RQ4 same frames in every held-out cell", all(set(r["frame_ids"]) == ids for r in held), True)
agree = 0; maxpos = (-9, None)
for r in EX:
    g, c, s = T[(r["det"], r["workload"], r["level"], r["res"])][r["attack"]]
    pred = 1 - s / c; real = 1 - sum(len(p[2]) for p in r["per_frame"]) / sum(len(p[1]) for p in r["per_frame"])
    q = next(x for x in S["rq4"] if (x["det"], x["level"], x["res"], x["attack"], x["split"], x["workload"]) == (r["det"], r["level"], r["res"], r["attack"], r["split"], r["workload"]))
    assert abs(q["R_predicted"] - pred) < 6e-4 and abs(q["R_realised"] - real) < 6e-4, q
    ok = q["diff_ci"][0] <= 0 <= q["diff_ci"][1] or abs(real - pred) <= 0.03
    if r["split"] == "heldout":
        agree += ok
        if real - pred > maxpos[0]: maxpos = (real - pred, (r["det"], r["level"], r["res"], r["attack"]), q["diff_ci"])
chk("RQ4 held-out cells agreeing", agree, 31)
chk("RQ4 largest positive diff", maxpos[0], 0.053); print("   ", maxpos)
x = next(q for q in S["rq4"] if q["split"] == "heldout" and q["det"] == "frcnn" and q["level"] == "ft-pruned-75" and q["res"] == "low" and q["attack"] == "identity20")
chk("RQ4 exception realised", x["R_realised"], .582); chk("RQ4 exception predicted", x["R_predicted"], .688); chk("RQ4 exception diff", x["diff"], -.106)
chk("RQ4 exception CIlo", x["diff_ci"][0], -.190); chk("RQ4 exception CIhi", x["diff_ci"][1], -.018)
for att, real, pred in [("identity20", .220, .230), ("diff20", .465, .443)]:
    y = next(q for q in S["rq4"] if q["split"] == "heldout" and q["level"] == "jpeg30" and q["res"] == "high" and q["attack"] == att)
    chk(f"RQ4 jpeg30 high {att} realised", y["R_realised"], real); chk(f"RQ4 jpeg30 high {att} predicted", y["R_predicted"], pred)
chk("RQ4 max |rounding effect| held-out", max(abs(q["rounding_effect"]) for q in S["rq4"] if q["split"] == "heldout"), .012)
chk("RQ4 max |rounding effect| all", max(abs(q["rounding_effect"]) for q in S["rq4"]), .016)
chk("RQ4 linf all 1/255", all(r["linf_255_max"] == 1 for r in EX), True)
tb = {(q["workload"], q["level"]): q["diff"] for q in S["rq4"] if q["split"] == "table"}
for k, v in [(("kitti", "dense"), -.079), (("mot17", "dense"), -.036), (("kitti", "jpeg30"), -.036), (("mot17", "jpeg30"), -.040), (("visdrone", "dense"), -.025)]:
    chk(f"RQ4 table {k} diff", tb[k], v)
chk("RQ4 table coco/visdrone within -0.025..0", all(-0.0255 <= tb[(w, l)] <= 0.0005 for w in ("coco", "visdrone") for l in ("dense", "jpeg30")), True)
pipe = [r["pipeline_ms_median"] for r in EX]; a6 = [r["attack_ms_median"] for r in EX if r["attack"] == "pgd6"]; a20 = [r["attack_ms_median"] for r in EX if r["attack"] != "pgd6"]
chk("cost pipeline min", min(pipe), 15.0, 0.25); chk("cost pipeline max", max(pipe), 36.0, 0.15)
chk("cost pgd6 min", min(a6), 193.0, 0.5); chk("cost pgd6 max", max(a6), 242.0, 0.5); chk("cost pgd20 min", min(a20), 617.0, 0.5); chk("cost pgd20 max", max(a20), 1094.0, 0.2)

# ---- E4 INT8 from raw (fresh code; CIs checked against e4_summary.json)
E4R = {}
for f in glob.glob(F + "/e4/e4_int8_*.jsonl"):
    for l in open(f):
        r = json.loads(l); E4R[(r["det"], r["level"], r["workload"], r["res"])] = r
chk("E4 raw cells", len(E4R), 48)
def e4_pooled(det, lv, res):
    rs = [E4R[(det, lv, w, res)] for w in WL]
    g = sum(r["gt"] for r in rs); c8 = sum(sum(len(p[1]) for p in r["per_frame"]) for r in rs)
    R8 = {a: 1 - sum(sum(len(p[i]) for p in r["per_frame"]) for r in rs) / c8 for a, i in (("ste6", 2), ("ste20", 3), ("transfer20", 4))}
    E32, R32, _ = pooled(det, lv, res)
    return 1 - c8 / g, E32, max(R8.values()), R32, R8
S4 = json.load(open(L + "/e4_summary_full.json"))
E4ROWS = [("frcnn", "dense", "high", .722, .716, .864, .804, -.059, (-.072, -.046), "0/9/3"), ("frcnn", "dense", "low", .893, .889, .743, .659, -.083, (-.107, -.060), None),
          ("frcnn", "ft-pruned-75", "high", .725, .727, .855, .815, -.039, (-.051, -.027), "0/9/3"), ("frcnn", "ft-pruned-75", "low", .880, .884, .736, .679, -.057, (-.078, -.035), None),
          ("yolo", "dense", "high", .514, .535, .656, .666, .010, (-.003, .022), "3/0/9"), ("yolo", "dense", "low", .699, .723, .644, .645, .001, (-.014, .016), None),
          ("yolo", "ft-pruned-75", "high", .500, .517, .653, .680, .027, (.015, .038), "6/0/6"), ("yolo", "ft-pruned-75", "low", .712, .726, .637, .657, .020, (.006, .035), None)]
for det, lv, res, e32, e8, r32, r8, dR, cl, cnt in E4ROWS:
    E8, E32, R8w, R32w, R8 = e4_pooled(det, lv, res); n = f"E4 {det} {lv} {res}"
    chk(n + " E fp32", E32, e32); chk(n + " E int8", E8, e8); chk(n + " R fp32", R32w, r32); chk(n + " R int8", R8w, r8); chk(n + " dR", R8w - R32w, dR)
    chk(n + " strongest ste20", max(R8, key=R8.get), "ste20")
    c = next(x for x in S4["pooled"] if (x["det"], x["level"], x["res"]) == (det, lv, res))
    chk(n + " CIlo", c["dR_ci"][0], cl[0]); chk(n + " CIhi", c["dR_ci"][1], cl[1])
    if cnt:
        cs = [x for x in S4["cells"] if x["det"] == det and x["level"] == lv]
        chk(n + " cell counts", "%d/%d/%d" % (sum(x["dR_ci"][0] > 0 for x in cs), sum(x["dR_ci"][1] < 0 for x in cs), sum(x["dR_ci"][0] <= 0 <= x["dR_ci"][1] for x in cs)), cnt)
chk("E4 strongest ste20 in every pooled cell (all res)", all(max(e4_pooled(d, l, r)[4], key=e4_pooled(d, l, r)[4].get) == "ste20" for d in ("frcnn", "yolo") for l in ("dense", "ft-pruned-75") for r in ("high", "mid", "low")), True)
chk("E4 frcnn dense high transfer", e4_pooled("frcnn", "dense", "high")[4]["transfer20"], .731)
chk("E4 fp32 clean hits match E1/E2 in 48 cells", sum(r["fp32_clean_hits"] == T[(d, w, lv, res)]["identity20"][1] for (d, lv, w, res), r in E4R.items()), 48)
fd = [r["fp32_R_pgd20"] - (1 - T[(d, w, lv, res)]["identity20"][2] / T[(d, w, lv, res)]["identity20"][1]) for (d, lv, w, res), r in E4R.items()]
chk("E4 fp32 R diff mean", sum(fd) / len(fd), .001, .0011); chk("E4 fp32 R diff min", min(fd), -.018, .0011); chk("E4 fp32 R diff max", max(fd), .033, .0011)

# ---- E4b from raw
E4B = {}
for f in glob.glob(F + "/e4b/e4b_strong_frcnn_*.jsonl"):
    for l in open(f):
        r = json.loads(l); E4B[(r["level"], r["workload"])] = r
chk("E4b raw cells", len(E4B), 8); chk("E4b all high res", all(r["res"] == "high" for r in E4B.values()), True)
chk("E4b int8 clean hits identical to E4 (per frame)", all(p[1] == q[1] for (lv, w), r in E4B.items() for p, q in zip(E4R[("frcnn", lv, w, "high")]["per_frame"], r["per_frame"])), True)
S4b = json.load(open(L + "/e4b_summary_full.json"))
def e4b(lv, wls):
    c8 = sum(len(p[1]) for w in wls for p in E4R[("frcnn", lv, w, "high")]["per_frame"])
    R = {a: 1 - sum(len(p[i]) for w in wls for p in E4R[("frcnn", lv, w, "high")]["per_frame"]) / c8 for a, i in (("ste6", 2), ("ste20", 3), ("transfer20", 4))}
    R.update({a: 1 - sum(len(p[i]) for w in wls for p in E4B[(lv, w)]["per_frame"]) / c8 for a, i in (("ste100", 2), ("soft20", 3), ("hybrid20", 4))})
    c32 = sum(T[("frcnn", w, lv, "high")]["pgd6"][1] for w in wls)
    r32 = max(1 - sum(T[("frcnn", w, lv, "high")][a][2] for w in wls) / c32 for a in ("pgd6", "identity20"))
    cf = sum(len(p[5]) for w in wls for p in E4B[(lv, w)]["per_frame"]); sf = sum(len(p[6]) for w in wls for p in E4B[(lv, w)]["per_frame"])
    return R, r32, 1 - sf / cf
E4BROWS = [("dense", "pooled", .864, .804, .898, .035, (.023, .046)), ("dense", "coco", .804, .707, .821, .017, (-.013, .047)), ("dense", "kitti", .798, .696, .810, .013, (-.018, .045)),
           ("dense", "mot17", .837, .782, .907, .071, (.049, .092)), ("dense", "visdrone", .986, .974, .997, .012, (.001, .024)),
           ("ft-pruned-75", "pooled", .855, .815, .898, .043, (.032, .055)), ("ft-pruned-75", "coco", .756, .711, .801, .046, (.010, .079)),
           ("ft-pruned-75", "kitti", .820, .739, .847, .027, (.001, .055)), ("ft-pruned-75", "mot17", .844, .809, .911, .067, (.048, .085)),
           ("ft-pruned-75", "visdrone", .979, .976, .993, .015, (.003, .028))]
for lv, sc, r32, r8e4, r8, dR, cl in E4BROWS:
    R, R32, _ = e4b(lv, WL if sc == "pooled" else [sc]); n = f"E4b {lv} {sc}"
    w4 = max(R[a] for a in ("ste6", "ste20", "transfer20")); w = max(R.values())
    chk(n + " R fp32", R32, r32); chk(n + " int8 E4", w4, r8e4); chk(n + " int8 all", w, r8); chk(n + " dR", w - R32, dR)
    chk(n + " strongest", max(R, key=R.get), "ste100")
    c = next(x for x in S4b["pooled"] + S4b["cells"] if x["level"] == lv and x["wl"] == sc)
    chk(n + " CIlo", c["dR_ci"][0], cl[0]); chk(n + " CIhi", c["dR_ci"][1], cl[1])
cs = S4b["cells"]
chk("E4b cell counts", "%d/%d/%d" % (sum(x["dR_ci"][0] > 0 for x in cs), sum(x["dR_ci"][1] < 0 for x in cs), sum(x["dR_ci"][0] <= 0 <= x["dR_ci"][1] for x in cs)), "6/0/2")
for lv, vals in (("dense", (.632, .804, .731, .898, .039, .862)), ("ft-pruned-75", (.652, .815, .768, .898, .039, .856))):
    R = e4b(lv, WL)[0]
    for a, v in zip(("ste6", "ste20", "transfer20", "ste100", "soft20", "hybrid20"), vals): chk(f"E4b {lv} pooled {a}", R[a], v)
chk("E4b soft20 max over cells", max(e4b(lv, [w])[0]["soft20"] for lv in ("dense", "ft-pruned-75") for w in WL), .067)
chk("E4b diag dense", e4b("dense", WL)[2], .808); chk("E4b diag ft-pruned-75", e4b("ft-pruned-75", WL)[2], .822)
chk("E4b gain_real false (dense, ft-pruned-75)", S4b["gain_real"] == {"dense": False, "ft-pruned-75": False}, True)
dE = [e4_pooled("frcnn", lv, "high") for lv in ("dense", "ft-pruned-75")]
chk("INT8 answer dE dense", dE[0][0] - dE[0][1], -.006); chk("INT8 answer dE ft-pruned-75", dE[1][0] - dE[1][1], .002)

# ---- Protocol ablation (points recomputed from raw aggregates; CIs checked against ablation.json)
AB = json.load(open(L + "/ablation.json"))
def wr(det, lv, res, atts):
    c = sum(T[(det, w, lv, res)]["pgd6"][1] for w in WL)
    return max(1 - sum(T[(det, w, lv, res)][a][2] for w in WL) / c for a in atts)
ABROWS = [("A1", "yolo", "jpeg30", "dense", "high", ["pgd6", "identity20"], -.350, (-.371, -.329)),
          ("A1", "yolo", "jpeg50", "dense", "high", ["pgd6", "identity20"], -.279, (-.299, -.259)),
          ("A1", "yolo", "bit3", "dense", "high", ["pgd6", "identity20"], .002, (-.018, .021)),
          ("A2", "frcnn", "pruned-50", "dense", "high", ["pgd6"], .024, (.012, .036)),
          ("A2", "frcnn", "ft-pruned-75", "ft-dense", "high", ["pgd6"], .011, (-.003, .025)),
          ("A2", "yolo", "pruned-50", "dense", "high", ["pgd6"], .090, (.071, .111)),
          ("A2", "yolo", "ft-pruned-75", "ft-dense", "high", ["pgd6"], .028, (.012, .044)),
          ("A2", "yolo", "blur10", "dense", "high", ["pgd6"], -.087, (-.104, -.067)),
          ("A2", "yolo", "jpeg30", "dense", "high", ["pgd6"], -.291, (-.310, -.270))]
for comp, det, a, b, res, atts, dR, cl in ABROWS:
    n = f"ABL {comp} {det} {a}-{b}"
    chk(n + " dR", wr(det, a, res, atts) - wr(det, b, res, atts), dR)
    r = next(x for x in AB["rows"] if x["component"].startswith(comp) and x["det"] == det and x["a"] == a and x["b"] == b)
    chk(n + " CIlo", r["ablated"]["dR_ci"][0], cl[0]); chk(n + " CIhi", r["ablated"]["dR_ci"][1], cl[1])
    full = pooled(det, a, res)[1] - pooled(det, b, res)[1]; chk(n + " full dR = ledger contrast", r["full"]["dR"], full, 1e-9)
for det, dR, cl in (("frcnn", -.096, (-.129, -.064)), ("yolo", -.001, (-.030, .027))):
    n = f"ABL A2 {det} dense low-high"
    chk(n + " dR", wr(det, "dense", "low", ["pgd6"]) - wr(det, "dense", "high", ["pgd6"]), dR)
    r = next(x for x in AB["rows"] if x["det"] == det and x["a"] == "dense@low")
    chk(n + " CIlo", r["ablated"]["dR_ci"][0], cl[0]); chk(n + " CIhi", r["ablated"]["dR_ci"][1], cl[1])
for lv, name, atts, dR, cl in (("dense", "STE PGD-20 only", ["ste20"], -.059, None), ("dense", "FP32 transfer only", ["transfer20"], -.132, (-.146, -.118)),
                               ("ft-pruned-75", "STE PGD-20 only", ["ste20"], -.039, None), ("ft-pruned-75", "FP32 transfer only", ["transfer20"], -.087, (-.099, -.074))):
    R = e4b(lv, WL)[0]; R32 = e4b(lv, WL)[1]; n = f"ABL A4 {lv} {name}"
    chk(n + " dR", max(R[a] for a in atts) - R32, dR)
    r = next(x for x in AB["rows"] if x["component"].endswith(name) and x["a"].startswith(lv + "@"))
    chk(n + " full dR = E4b pooled", r["full"]["dR"], max(R.values()) - R32, 1e-9)
    if cl: chk(n + " CIlo", r["ablated"]["dR_ci"][0], cl[0]); chk(n + " CIhi", r["ablated"]["dR_ci"][1], cl[1])
# ---- E4c FP32 PGD-100 from raw (fresh code; CIs checked against e4c_summary_full.json)
E4C = {}
for f in glob.glob(F + "/e4c/e4c_fp32pgd100_frcnn_*.jsonl"):
    for l in open(f):
        if l.strip():
            r = json.loads(l); E4C[(r["level"], r["workload"])] = r
chk("E4c raw cells", len(E4C), 8); chk("E4c all high res", all(r["res"] == "high" for r in E4C.values()), True)
PF6 = {}
for f in glob.glob(F + "/e1/*_pgd6.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["eps"] == 0.004 and r["res"] == "high": PF6[(r["level"], r["workload"])] = r["per_frame"]
chk("E4c fp32 clean hits = E1 (per frame)", all(len(r["per_frame"]) == len(PF6[k]) and all(len(p[1]) == t[1] for p, t in zip(r["per_frame"], PF6[k])) for k, r in E4C.items()), True)
S4c = json.load(open(L + "/e4c_summary_full.json"))
def e4c(lv, wls):
    c32 = sum(T[("frcnn", w, lv, "high")]["pgd6"][1] for w in wls)
    r100 = 1 - sum(len(p[2]) for w in wls for p in E4C[(lv, w)]["per_frame"]) / c32
    R8, r20 = e4b(lv, wls)[0], e4b(lv, wls)[1]
    return r100, r20, max(R8.values()), max(R8[a] for a in ("ste6", "ste20", "transfer20"))
E4CROWS = [("dense", "pooled", .941, .898, -.043, (-.053, -.033)), ("dense", "coco", .870, .821, -.049, (-.076, -.023)),
           ("dense", "kitti", .890, .810, -.079, (-.105, -.056)), ("dense", "mot17", .957, .907, -.050, (-.070, -.031)),
           ("dense", "visdrone", .997, .997, .000, (-.005, .005)), ("ft-pruned-75", "pooled", .918, .898, -.020, (-.030, -.009)),
           ("ft-pruned-75", "coco", .844, .801, -.042, (-.073, -.014)), ("ft-pruned-75", "kitti", .878, .847, -.031, (-.061, .000)),
           ("ft-pruned-75", "mot17", .927, .911, -.016, (-.032, .000)), ("ft-pruned-75", "visdrone", .992, .993, .001, (-.005, .009))]
for lv, sc, r100, r8, dR, cl in E4CROWS:
    R100, R20, W8, _ = e4c(lv, WL if sc == "pooled" else [sc]); n = f"E4c {lv} {sc}"
    w32 = max(R100, R20)
    chk(n + " R fp32 pgd100", R100, r100); chk(n + " pgd100 is fp32 worst", R100 >= R20, True); chk(n + " int8 worst", W8, r8)
    chk(n + " dR", W8 - w32, dR)
    c = next(x for x in S4c["pooled"] + S4c["cells"] if x["level"] == lv and x["wl"] == sc)
    chk(n + " dR = summary", c["dR"], W8 - w32, 1e-9)
    chk(n + " CIlo", c["dR_ci"][0], cl[0]); chk(n + " CIhi", c["dR_ci"][1], cl[1])
cs = S4c["cells"]
chk("E4c cell counts", "%d/%d/%d" % (sum(x["dR_ci"][0] > 0 for x in cs), sum(x["dR_ci"][1] < 0 for x in cs), sum(x["dR_ci"][0] <= 0 <= x["dR_ci"][1] for x in cs)), "0/6/2")
chk("E4c verdict", "/".join(x["verdict"] for x in S4c["pooled"]), "int8 protective/int8 protective")
for lv, gain, cl in (("dense", .077, (.066, .089)), ("ft-pruned-75", .063, (.053, .074))):
    R100, R20, _, _ = e4c(lv, WL); c = next(x for x in S4c["pooled"] if x["level"] == lv)
    chk(f"E4c {lv} pgd100 gain", R100 - R20, gain); chk(f"E4c {lv} gain CIlo", c["fp32_pgd100_gain_ci"][0], cl[0]); chk(f"E4c {lv} gain CIhi", c["fp32_pgd100_gain_ci"][1], cl[1])
for lv, rows in (("dense", ((-.137, (-.151, -.123)), (.035, (.023, .047)), (-.059, (-.073, -.046)))),
                 ("ft-pruned-75", ((-.103, (-.117, -.088)), (.043, (.032, .055)), (-.039, (-.052, -.028))))):
    R100, R20, W8, W8e4 = e4c(lv, WL); c = next(x for x in S4c["pooled"] if x["level"] == lv)["ablation"]
    for (k, pt), (want, cl) in zip((("int8_strong_removed", W8e4 - max(R100, R20)), ("fp32_pgd100_removed", W8 - R20),
                                    ("both_removed_20_step", W8e4 - R20)), rows):
        n = f"E4c ABL {lv} {k}"
        chk(n + " dR", pt, want); chk(n + " = summary", c[k]["dR"], pt, 1e-9)
        chk(n + " CIlo", c[k]["dR_ci"][0], cl[0]); chk(n + " CIhi", c[k]["dR_ci"][1], cl[1])

print("\nFAILED:", fails if fails else "none")
