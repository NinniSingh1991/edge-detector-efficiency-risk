"""E3: blur selection check and executed-attack validation (RQ4).

Job "blurids" (blur check)
    YOLOv8n dense and blur10, every workload x resolution, PGD-6 and identity PGD-20, exactly the E2
    protocol (same frames, seed, step size, start draw), but the journal keeps the indices of the clean
    hits and of the surviving hits of every frame. R can then be recomputed on the ground-truth objects
    that both configurations detect cleanly, which removes the selection of easy objects by the blur.

Job "exec" (RQ4)
    The attack is executed through the deployed pipeline instead of the measurement harness:
      1. the adversary perturbs the native-resolution frame (L-inf eps 0.004), with the pipeline's
         resize (bilinear, antialiased) and front end inside the attack loop (identity BPDA, exact
         gradient for blur, or the differentiable surrogate for diff20);
      2. the adversarial frame is rounded to 8 bits and written as PNG, as a camera or ingest stage
         would deliver it;
      3. the pipeline decodes the PNG, resizes it with PIL (the deployed resize), applies the real
         front end (PIL JPEG, bit reduction, blur) and runs the detector at its operating point.
    Clean hits come from the same pipeline on the unmodified frame. R is computed as in the tables.
    Frames: --split heldout draws COCO val2017 person frames that are not among the 200 table frames;
    --split table re-uses the 200 table frames (isolates the pipeline from the frame sample).
    Each row also keeps the result without 8-bit rounding (float frame, torch resize) and the timing of
    the attack and of one clean pipeline pass.

Run (Kaggle):  python e3_check.py blurids --workload coco --attack pgd6 --bundle B
               python e3_check.py exec --det yolo --level jpeg30 --res high --attack diff20 --split heldout
"""
import argparse
import io
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EPS = 0.004
SEED_E3 = 20261208


def setup(bundle):
    sys.path.insert(0, bundle)
    import run_gpu  # noqa: F401
    import measure_rcm2 as M2
    import measure_rcm3 as R3
    import measure_adaptive as MA
    from measure_rcm import _iou
    return run_gpu, M2, R3, MA, _iou


# ------------------------------------------------------------------------------- detectors
class Yolo:
    def __init__(self, level, ckdir, dev):
        import e2_yolo as Y
        self.Y = Y
        _, sp, ft, tfm = next(l for l in Y.LEVELS_E2 if l[0] == level)
        self.m, self.tfm, self.dev = Y.build(sp, ft, ckdir, dev), tfm, dev

    def boxes(self, x):
        return self.Y.detect(self.m, x, self.cls)

    def loss(self, inp, tgt):
        Y = self.Y
        h, w = Y.pad32(inp).shape[-2:]
        b = tgt["boxes"]
        xywh = torch.stack([(b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h,
                            (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / h], 1)
        batch = dict(batch_idx=torch.zeros(len(b), device=self.dev),
                     cls=torch.full((len(b), 1), float(Y.YOLO_CLS[self.cls]), device=self.dev), bboxes=xywh)
        loss, _ = self.m.loss(batch, self.m(Y.pad32(inp)[None]))
        return loss.sum()


class Frcnn:
    def __init__(self, level, ckdir, dev, M2, R3):
        import torchvision
        import e1_frcnn as E1
        _, base, sp, tfm = next(l for l in E1.LEVELS_E1 if l[0] == level)
        if base == "mnv3ft":
            ck = torch.load(os.path.join(ckdir, "mnv3_ft_s%02d.pt" % round(100 * sp)), map_location="cpu")
            m = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None,
                                                                                num_classes=91)
            m.load_state_dict(ck["state"])
            m = m.eval().to(dev)
        else:
            import run_gpu
            m = run_gpu.build(base, sp)
        for p in m.parameters():
            p.requires_grad_(False)
        self.m, self.tfm, self.M2, self.R3 = m, tfm, M2, R3

    def boxes(self, x):
        self.R3.pin(self.m, x)
        self.m.eval()
        with torch.no_grad():
            out = self.m([x])[0]
        keep = (out["labels"] == self.R3.COCO_ID[self.cls]) & (out["scores"] >= self.M2.SCORE_TH)
        return out["boxes"][keep]

    def loss(self, inp, tgt):
        self.R3.pin(self.m, inp)
        self.m.train()
        for mod in self.m.modules():
            if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm, torch.nn.Dropout)):
                mod.eval()
        return sum(self.m([inp], [tgt]).values())


# ------------------------------------------------------------------------------- job blurids
def blurids(a):
    run_gpu, M2, R3, MA, _iou = setup(a.bundle)
    import e2_yolo as Y
    dev = run_gpu.DEV
    steps = 6 if a.attack == "pgd6" else 20

    def hits(m, x, tgt, tfm, cls):
        det = Y.detect(m, M2.apply_tfm(x, tfm), cls)
        if len(det) == 0:
            return set()
        return {i for i, g in enumerate(tgt["boxes"]) if _iou(g, det).max().item() >= 0.5}

    def pgd(m, x, tgt, tfm, cls):                       # identical to e2_yolo.measure.pgd
        h, w = Y.pad32(x).shape[-2:]
        b = tgt["boxes"]
        xywh = torch.stack([(b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h,
                            (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / h], 1)
        batch = dict(batch_idx=torch.zeros(len(b), device=dev),
                     cls=torch.full((len(b), 1), float(Y.YOLO_CLS[cls]), device=dev), bboxes=xywh)
        alpha = max(EPS / max(1, steps) * 2.0, 1e-3)
        delta = torch.zeros_like(x, device="cpu").uniform_(-EPS, EPS).to(dev).requires_grad_(True)
        for _ in range(steps):
            adv = (x + delta).clamp(0, 1)
            inp = M2.apply_tfm(adv, tfm, grad=True)
            loss, _ = m.loss(batch, m(Y.pad32(inp)[None]))
            g, = torch.autograd.grad(loss.sum(), delta)
            delta = (delta + alpha * g.sign()).clamp(-EPS, EPS).detach().requires_grad_(True)
        return (x + delta).clamp(0, 1).detach()

    os.makedirs(R3.RESULTS, exist_ok=True)
    journal = os.path.join(R3.RESULTS, "e3_blurids_%s_%s.jsonl" % (a.workload, a.attack))
    done = set()
    if os.path.exists(journal):
        done = {(r["level"], r["res"]) for r in map(json.loads, filter(str.strip, open(journal, encoding="utf8")))}
    frames, cls = R3.workload_frames(a.workload, a.frames)
    for lname in ("dense", "blur10"):
        _, sp, ft, tfm = next(l for l in Y.LEVELS_E2 if l[0] == lname)
        model = None
        for rname, rel in R3.SCALES:
            if (lname, rname) in done:
                continue
            model = model or Y.build(sp, ft, a.ckdir, dev)
            torch.manual_seed(R3.SEED)
            t0, per_frame = time.time(), []
            for rec in frames:
                x, s = R3.load(rec, rel)
                tgt = R3.targets(rec, s, x.shape, cls)
                if tgt is None:
                    continue
                ch = hits(model, x, tgt, tfm, cls)
                surv = (ch & hits(model, pgd(model, x, tgt, tfm, cls), tgt, tfm, cls)) if ch else set()
                per_frame.append([len(tgt["boxes"]), sorted(ch), sorted(surv)])
            gt = sum(p[0] for p in per_frame)
            c = sum(len(p[1]) for p in per_frame)
            sv = sum(len(p[2]) for p in per_frame)
            row = dict(detector="yolov8n", workload=a.workload, level=lname, tfm=tfm, res=rname, attack=a.attack,
                       eps=EPS, steps=steps, frames=len(per_frame), gt=gt, clean_hits=c, survived=sv,
                       E=round(1 - c / max(1, gt), 4), R=round(1 - sv / max(1, c), 4), per_frame=per_frame,
                       secs=round(time.time() - t0, 1))
            with open(journal, "a", encoding="utf8") as jf:
                jf.write(json.dumps(row) + "\n")
            print("blurids %-6s %-10s %-7s %-4s E %.3f R %.3f" % (a.workload, a.attack, lname, rname, row["E"],
                                                                  row["R"]), flush=True)


# ---------------------------------------------------------------------------------- job exec
def heldout_coco(R3, n):
    """COCO val2017 person frames that are not among the 200 table frames, fixed seed."""
    import measure_rcm as RC
    table = {r["id"] for r in R3.coco_frames(200)[0]}
    js = json.load(open(RC.ensure_data(), encoding="utf8"))
    has = {}
    for an in js["annotations"]:
        if an["category_id"] == 1 and not an.get("iscrowd", 0):
            has.setdefault(an["image_id"], []).append(an["bbox"])
    imgs = {im["id"]: im for im in js["images"]}
    pool = sorted(i for i in has if i not in table)
    ids = sorted(random.Random(SEED_E3).sample(pool, n))
    root = os.environ.get("COCO_VAL_DIR", "")
    return [dict(id=i, file=os.path.join(root, imgs[i]["file_name"]), boxes=has[i], label=1) for i in ids], "person"


def png_roundtrip(x):
    a = (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    buf.seek(0)
    return Image.open(buf).convert("RGB"), a


def exec_job(a):
    run_gpu, M2, R3, MA, _iou = setup(a.bundle)
    dev = run_gpu.DEV
    steps = 6 if a.attack == "pgd6" else 20
    det = Yolo(a.level, a.ckdir, dev) if a.det == "yolo" else Frcnn(a.level, a.ckdir, dev, M2, R3)
    rel = dict(R3.SCALES)[a.res]
    if a.split == "heldout":
        frames, cls = heldout_coco(R3, a.frames)
    else:
        frames, cls = R3.workload_frames(a.workload, a.frames)
        frames = [dict(r, file=run_gpu._local(r["file"])) for r in frames]
    det.cls = cls
    tfm = det.tfm

    def front(x, grad):
        if not grad:
            return M2.apply_tfm(x, tfm)
        return MA.apply_diff(x, tfm, grad=True) if a.attack == "diff20" else M2.apply_tfm(x, tfm, grad=True)

    def hits_of(x, tgt):
        d = det.boxes(front(x, False))
        if len(d) == 0:
            return set()
        return {i for i, g in enumerate(tgt["boxes"]) if _iou(g, d).max().item() >= 0.5}

    def pipeline(img, size, tgt):
        """Deployed path: PIL resize of the 8-bit frame, real front end, detector."""
        if img.size != size:
            img = img.resize(size, Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).to(dev)
        return hits_of(x, tgt)

    def resize_t(x, hw):
        if tuple(x.shape[1:]) == hw:
            return x
        return F.interpolate(x[None], size=hw, mode="bilinear", antialias=True, align_corners=False)[0]

    out_dir = os.environ.get("ARGUS_RES", "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = "%s_%s_%s_%s_%s_%s" % (a.split, a.workload if a.split == "table" else "coco", a.det, a.level, a.res, a.attack)
    journal = os.path.join(out_dir, "e3_exec_%s.jsonl" % tag)
    if os.path.exists(journal):
        print("exists", journal)
        return
    alpha = max(EPS / max(1, steps) * 2.0, 1e-3)
    gen = torch.Generator().manual_seed(SEED_E3)
    per_frame, t_att, t_pipe, linf = [], [], [], []
    for rec in frames:
        img0 = Image.open(rec["file"]).convert("RGB")
        w0, h0 = img0.size
        s = R3.base_scale(w0, h0) * rel
        size = (max(32, round(w0 * s)), max(32, round(h0 * s)))
        hw = (size[1], size[0])
        tgt = R3.targets(rec, s, (3, hw[0], hw[1]), cls)
        if tgt is None:
            continue
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        ch = pipeline(img0, size, tgt)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_pipe.append(time.time() - t0)
        if not ch:
            per_frame.append([len(tgt["boxes"]), [], [], []])
            continue
        x0 = torch.from_numpy(np.asarray(img0, dtype=np.float32) / 255.0).permute(2, 0, 1).to(dev)
        t0 = time.time()
        delta = (torch.rand(x0.shape, generator=gen) * 2 - 1).mul_(EPS).to(dev).requires_grad_(True)
        for _ in range(steps):
            adv = (x0 + delta).clamp(0, 1)
            loss = det.loss(front(resize_t(adv, hw), True), tgt)
            g, = torch.autograd.grad(loss, delta)
            delta = (delta + alpha * g.sign()).clamp(-EPS, EPS).detach().requires_grad_(True)
        adv = (x0 + delta).clamp(0, 1).detach()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_att.append(time.time() - t0)
        img_adv, a8 = png_roundtrip(adv)
        linf.append(int(np.abs(a8.astype(np.int16) - np.asarray(img0, dtype=np.int16)).max()))
        surv = ch & pipeline(img_adv, size, tgt)
        with torch.no_grad():
            surv_f = ch & hits_of(resize_t(adv, hw), tgt)       # no 8-bit rounding, torch resize
        per_frame.append([len(tgt["boxes"]), sorted(ch), sorted(surv), sorted(surv_f)])
    gt = sum(p[0] for p in per_frame)
    c = sum(len(p[1]) for p in per_frame)
    sv = sum(len(p[2]) for p in per_frame)
    sf = sum(len(p[3]) for p in per_frame)
    row = dict(det=a.det, level=a.level, tfm=tfm, res=a.res, attack=a.attack, split=a.split,
               workload="coco" if a.split == "heldout" else a.workload, eps=EPS, steps=steps,
               frames=len(per_frame), gt=gt, clean_hits=c, survived=sv, survived_float=sf,
               E=round(1 - c / max(1, gt), 4), R=round(1 - sv / max(1, c), 4), R_float=round(1 - sf / max(1, c), 4),
               linf_255_max=max(linf) if linf else None, linf_255_mean=float(np.mean(linf)) if linf else None,
               attack_ms_median=round(1000 * float(np.median(t_att)), 1) if t_att else None,
               pipeline_ms_median=round(1000 * float(np.median(t_pipe)), 1), device=str(dev),
               gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
               frame_ids=[r.get("id", r.get("file")) for r in frames][:len(frames)], per_frame=per_frame)
    with open(journal, "w", encoding="utf8") as jf:
        jf.write(json.dumps(row) + "\n")
    print("exec %-7s %-5s %-12s %-4s %-10s E %.3f R %.3f R_float %.3f attack %s ms" % (
        a.split, a.det, a.level, a.res, a.attack, row["E"], row["R"], row["R_float"], row["attack_ms_median"]),
        flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("blurids", "exec"))
    ap.add_argument("--bundle", default="")
    ap.add_argument("--ckdir", default="")
    ap.add_argument("--workload", default="coco")
    ap.add_argument("--attack", choices=("pgd6", "identity20", "diff20"), default="pgd6")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--det", choices=("yolo", "frcnn"), default="yolo")
    ap.add_argument("--level", default="dense")
    ap.add_argument("--res", default="high")
    ap.add_argument("--split", choices=("heldout", "table"), default="heldout")
    a = ap.parse_args()
    blurids(a) if a.job == "blurids" else exec_job(a)
