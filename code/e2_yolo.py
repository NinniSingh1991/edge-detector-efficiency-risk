"""E2: the same measurement on a second detector family, YOLOv8n (one-stage, anchor-free).

Everything except the detector is taken unchanged from the existing study: frames, resolution
ladder, input transforms, BPDA and differentiable surrogates, attack budget and step counts,
the hit rule (IoU >= 0.5 with a ground-truth box of the target class) and the R/E definitions.

Detector-specific choices, fixed before the run:
  * Score threshold 0.25 and NMS IoU 0.7 (the Ultralytics deployment defaults); the Faster R-CNN
    tables use torchvision's 0.5. Each detector is measured at its own default operating point.
  * The frame is padded (bottom/right, grey 114) to a multiple of 32 after the front-end
    transform, so a lower resolution is a smaller tensor, as for Faster R-CNN.
  * Attack loss: the detector's own training loss (Ultralytics v8DetectionLoss: box + cls + DFL)
    with BatchNorm in evaluation mode, mirroring measure_rcm2.pgd.
  * Pruning: global L1 unstructured on every Conv2d weight; fine-tuning 20,000 COCO train2017 images,
    2 epochs, batch 16, 640 letterbox, AdamW lr 1.19e-4 (the Ultralytics 'auto' choice for runs of
    under 10,000 iterations), cosine decay, mixed precision.

Jobs: train --sparsity s | measure --workload w --attack pgd6|identity20|diff20
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
import torch.nn.utils.prune as prune

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WEIGHTS = os.environ.get("YOLO_WEIGHTS", "yolov8n.pt")
CONF, IOU_NMS = 0.25, 0.7
YOLO_CLS = {"person": 0, "car": 2}

LEVELS_E2 = [
    ("dense",        0.00, None,  "none"),
    ("pruned-50",    0.50, None,  "none"),
    ("pruned-75",    0.75, None,  "none"),
    ("ft-dense",     0.00, "ft",  "none"),
    ("ft-pruned-50", 0.50, "ft",  "none"),
    ("ft-pruned-75", 0.75, "ft",  "none"),
    ("jpeg50",       0.00, None,  "jpeg-50"),
    ("jpeg30",       0.00, None,  "jpeg-30"),
    ("bit3",         0.00, None,  "bit-3"),
    ("blur10",       0.00, None,  "blur-1.0"),
]
TRANSFORM_LEVELS = ("jpeg50", "jpeg30", "bit3")


def convs(m):
    return [(mod, "weight") for mod in m.modules() if isinstance(mod, torch.nn.Conv2d)]


def base_model():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    m = YOLO(WEIGHTS).model.float()
    m.args = get_cfg()
    return m


def build(sparsity, ft, ckdir, dev):
    m = base_model()
    if ft:
        ck = torch.load(os.path.join(ckdir, "yolov8n_ft_s%02d.pt" % round(100 * sparsity)), map_location="cpu")
        m.load_state_dict(ck["state"])
    elif sparsity > 0:
        prune.global_unstructured(convs(m), pruning_method=prune.L1Unstructured, amount=sparsity)
        for mod, name in convs(m):
            prune.remove(mod, name)
    m.criterion = None
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval().to(dev)


def pad32(x):
    h, w = x.shape[-2:]
    return F.pad(x, (0, (32 - w % 32) % 32, 0, (32 - h % 32) % 32), value=114 / 255.0)


def detect(m, x, cls):
    from ultralytics.utils import ops
    with torch.no_grad():
        y = m(pad32(x)[None])
        y = y[0] if isinstance(y, (tuple, list)) else y
        d = ops.non_max_suppression(y, conf_thres=CONF, iou_thres=IOU_NMS, classes=[YOLO_CLS[cls]])[0]
    return d[:, :4]


# ----------------------------------------------------------------------------------- training
def train(a):
    import coco_train as CT
    dev = torch.device("cuda")
    torch.manual_seed(CT.SEED)
    recs, cats = CT.subset(a.n)
    dl = torch.utils.data.DataLoader(CT.Yolo(recs, cats), batch_size=a.bs, shuffle=True, num_workers=a.workers,
                                     collate_fn=CT.yolo_collate, drop_last=True, persistent_workers=True)
    m = base_model()
    if a.sparsity > 0:
        prune.global_unstructured(convs(m), pruning_method=prune.L1Unstructured, amount=a.sparsity)
    for p in m.parameters():
        p.requires_grad_(True)
    m.to(dev).train()
    m.criterion = None
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=5e-4)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / 300) * 0.5 * (1 + math.cos(math.pi * it / total)))
    scaler = torch.amp.GradScaler()
    it, t0, log = 0, time.time(), []
    for ep in range(a.epochs):
        for xs, t in dl:
            xs, t = xs.to(dev, non_blocking=True), t.to(dev)
            batch = dict(batch_idx=t[:, 0], cls=t[:, 1:2], bboxes=t[:, 2:6])
            with torch.autocast("cuda", dtype=torch.float16):
                preds = m(xs)
            loss, items = m.loss(batch, [p.float() for p in preds])
            loss = loss.sum() / a.bs
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            it += 1
            if it % 100 == 0 or it == total:
                log.append((it, round(loss.item(), 4)))
                print("s=%.2f ep %d it %d/%d loss %.4f  %.1f min" % (a.sparsity, ep, it, total, loss.item(),
                                                                     (time.time() - t0) / 60), flush=True)
            if a.max_iters and it >= a.max_iters:
                break
        if a.max_iters and it >= a.max_iters:
            break
    if a.sparsity > 0:
        for mod, name in convs(m):
            prune.remove(mod, name)
    m.cpu().eval()
    tot = sum(mod.weight.numel() for mod, _ in convs(m))
    zero = sum(int((mod.weight == 0).sum()) for mod, _ in convs(m))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "yolov8n_ft_s%02d.pt" % round(100 * a.sparsity))
    torch.save(dict(state=m.state_dict(), sparsity_target=a.sparsity, sparsity_real=zero / tot, iters=it, n=a.n,
                    epochs=a.epochs, bs=a.bs, lr=a.lr, loss_log=log, minutes=round((time.time() - t0) / 60, 1)), path)
    print("saved", path, "real sparsity %.4f" % (zero / tot), flush=True)


# -------------------------------------------------------------------------------- measurement
def measure(a):
    sys.path.insert(0, a.bundle)
    import run_gpu  # noqa: F401  (frame paths and device handling of the published GPU runs)
    import measure_rcm2 as M2
    import measure_rcm3 as R3
    import measure_adaptive as MA
    from measure_rcm import _iou
    dev = run_gpu.DEV
    if a.attack == "diff20":
        M2.apply_tfm = MA.apply_diff
    steps = 6 if a.attack == "pgd6" else 20
    eps = 0.004

    def hits(m, x, tgt, tfm, cls):
        det = detect(m, M2.apply_tfm(x, tfm), cls)
        if len(det) == 0:
            return set()
        return {i for i, g in enumerate(tgt["boxes"]) if _iou(g, det).max().item() >= 0.5}

    def pgd(m, x, tgt, tfm, cls):
        h, w = pad32(x).shape[-2:]
        b = tgt["boxes"]
        xywh = torch.stack([(b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h,
                            (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / h], 1)
        batch = dict(batch_idx=torch.zeros(len(b), device=dev),
                     cls=torch.full((len(b), 1), float(YOLO_CLS[cls]), device=dev), bboxes=xywh)
        alpha = max(eps / max(1, steps) * 2.0, 1e-3)
        delta = torch.zeros_like(x, device="cpu").uniform_(-eps, eps).to(dev).requires_grad_(True)
        for _ in range(steps):
            adv = (x + delta).clamp(0, 1)
            inp = M2.apply_tfm(adv, tfm, grad=True)
            loss, _ = m.loss(batch, m(pad32(inp)[None]))
            g, = torch.autograd.grad(loss.sum(), delta)
            delta = (delta + alpha * g.sign()).clamp(-eps, eps).detach().requires_grad_(True)
        return (x + delta).clamp(0, 1).detach()

    os.makedirs(R3.RESULTS, exist_ok=True)
    journal = os.path.join(R3.RESULTS, "yolo_%s_%s.jsonl" % (a.workload, a.attack))
    done = set()
    if os.path.exists(journal):
        done = {(r["level"], r["res"]) for r in map(json.loads, filter(str.strip, open(journal, encoding="utf8")))}
    frames, cls = R3.workload_frames(a.workload, a.frames)
    levels = [l for l in LEVELS_E2 if (a.attack != "diff20" or l[0] in TRANSFORM_LEVELS)
              and (not a.only or l[0] in a.only.split(","))]
    for lname, sp, ft, tfm in levels:
        model = None
        for rname, rel in R3.SCALES:
            if (lname, rname) in done:
                continue
            model = model or build(sp, ft, a.ckdir, dev)
            torch.manual_seed(R3.SEED)
            t0 = time.time()
            n_gt = n_clean = n_surv = 0
            per_frame = []
            for rec in frames:
                x, s = R3.load(rec, rel)
                tgt = R3.targets(rec, s, x.shape, cls)
                if tgt is None:
                    continue
                n_gt += len(tgt["boxes"])
                ch = hits(model, x, tgt, tfm, cls)
                n_clean += len(ch)
                surv = (ch & hits(model, pgd(model, x, tgt, tfm, cls), tgt, tfm, cls)) if ch else set()
                n_surv += len(surv)
                per_frame.append([len(tgt["boxes"]), len(ch), len(surv)])
            E = 1.0 - n_clean / max(1, n_gt)
            R = 1.0 - n_surv / max(1, n_clean)
            row = dict(detector="yolov8n", workload=a.workload, cls=cls, level=lname, sparsity=sp, ft=bool(ft), tfm=tfm,
                       res=rname, rel_scale=rel, attack=a.attack, eps=eps, steps=steps, restarts=1,
                       frames=len(per_frame), gt=n_gt, clean_hits=n_clean, survived=n_surv, E=round(E, 4),
                       R=round(R, 4), per_frame=per_frame, conf=CONF, secs=round(time.time() - t0, 1))
            with open(journal, "a", encoding="utf8") as jf:
                jf.write(json.dumps(row) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
            print("yolo %-9s %-12s %-5s E %.3f R %.3f clean %5d %6.0f s" % (a.attack, lname, rname, E, R, n_clean,
                                                                           time.time() - t0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("train", "measure"))
    ap.add_argument("--sparsity", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.19e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_iters", type=int, default=0)
    ap.add_argument("--out", default="/kaggle/working/ckpt")
    ap.add_argument("--ckdir", default="/kaggle/working/ckpt")
    ap.add_argument("--bundle", default="")
    ap.add_argument("--workload", default="coco")
    ap.add_argument("--attack", choices=("pgd6", "identity20", "diff20"), default="pgd6")
    ap.add_argument("--only", default="")
    ap.add_argument("--frames", type=int, default=200)
    a = ap.parse_args()
    train(a) if a.job == "train" else measure(a)
