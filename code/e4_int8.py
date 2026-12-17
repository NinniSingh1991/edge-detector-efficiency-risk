"""E4: INT8 post-training quantization (W8A8) and adversarial risk.

Quantization: simulated W8A8, the scheme of TensorRT / NVIDIA pytorch-quantization.
  * weights of every Conv2d and Linear: symmetric INT8, per output channel, scale = max|w| / 127;
  * input activation of every Conv2d and Linear: symmetric INT8, per tensor, scale = a_max / 127, with a_max
    calibrated as the mean over calibration images of the 99.99th percentile of |x| (percentile calibration);
  * calibration: 256 COCO train2017 images (the fine-tuning pool, disjoint from every measured frame), loaded and
    resized exactly as the measured frames at high resolution;
  * YOLOv8n's DFL convolution (fixed weights 0..15, an integral, not a learned layer) is kept in float.
Rounding uses a straight-through estimator, so the forward pass is the INT8 arithmetic and the backward pass is
the gradient of the float model at the quantized point (BPDA for quantization).

Attacks on the INT8 model, eps 0.004, the E1/E2 step size and start draw:
  ste6        PGD-6 through the quantized model (STE)
  ste20       PGD-20 through the quantized model (STE)
  transfer20  PGD-20 crafted on the FP32 model of the same level, evaluated on the INT8 model
Worst case = max of the three. The FP32 model's own result for transfer20 is kept as a check against E1/E2.

Run: python e4_int8.py --det yolo --level dense --workload coco --bundle B --ckdir CK
"""
import argparse
import copy
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EPS = 0.004
PCT = 0.9999
MODE = {'round': 'ste'}          # 'ste' or 'soft' (cubic soft rounding in the backward pass)
N_CALIB = int(os.environ.get("E4_NCALIB", 256))


def fake_quantize(model, calib, forward, exclude=(), act_skip=()):
    mods = [(n, m) for n, m in model.named_modules()
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)) and not any(e in n for e in exclude)]
    stats = {n: [] for n, _ in mods}
    gen = torch.Generator().manual_seed(0)

    def collect(name):
        def hook(_, inp):
            a = inp[0].detach().abs().flatten().float()
            if a.numel() > 1_000_000:
                a = a[torch.randint(0, a.numel(), (1_000_000,), generator=gen).to(a.device)]
            stats[name].append(torch.quantile(a, PCT).item())
        return hook

    hs = [m.register_forward_pre_hook(collect(n)) for n, m in mods]
    with torch.no_grad():
        for x in calib:
            forward(x)
    for h in hs:
        h.remove()
    for n, m in mods:
        w = m.weight.data
        s_w = w.abs().reshape(w.shape[0], -1).amax(1).clamp_min(1e-12) / 127.0
        s_w = s_w.reshape(-1, *([1] * (w.dim() - 1)))
        m.weight.data = (w / s_w).round().clamp(-127, 127) * s_w
        amax = max(sum(stats[n]) / max(1, len(stats[n])), 1e-8)
        s_a = amax / 127.0

        if n in act_skip:
            continue

        def quant(_, inp, s=s_a):
            x = inp[0]
            q = (x / s).round().clamp(-128, 127) * s
            if MODE['round'] == 'soft':
                z = x / s
                soft = (z.round() + (z - z.round()) ** 3).clamp(-128, 127) * s
                return (soft + (q - soft).detach(),) + tuple(inp[1:])
            return (x + (q - x).detach(),) + tuple(inp[1:])
        m.register_forward_pre_hook(quant)
    return dict(layers=len(mods), excluded=list(exclude), act_skip=list(act_skip),
                amax_median=float(torch.tensor([sum(v) / max(1, len(v)) for v in stats.values()]).median()))


def main(a):
    sys.path.insert(0, a.bundle)
    import run_gpu
    import measure_rcm2 as M2
    import measure_rcm3 as R3
    from measure_rcm import _iou
    import e3_check as E3
    dev = run_gpu.DEV
    det32 = E3.Yolo(a.level, a.ckdir, dev) if a.det == "yolo" else E3.Frcnn(a.level, a.ckdir, dev, M2, R3)
    det8 = copy.copy(det32)
    det8.m = copy.deepcopy(det32.m)
    frames, cls = R3.workload_frames(a.workload, a.frames)
    det32.cls = det8.cls = cls

    # calibration images
    if a.calib_dir:
        import glob
        files = sorted(glob.glob(os.path.join(a.calib_dir, "*.jpg")))[:N_CALIB]
    else:
        import coco_train as CT
        files = [r["file"] for r in CT.subset(N_CALIB)[0]]
    calib = [R3.load(dict(file=f, boxes=[]), 1.0)[0] for f in files]
    calib = [x.to(dev) for x in calib]
    info = fake_quantize(det8.m, calib, lambda x: det8.boxes(x), exclude=("dfl",) if a.det == "yolo" else ())
    print(a.det, a.level, "quantized", info, flush=True)

    def hits(d, x, tgt):
        b = d.boxes(x)
        if len(b) == 0:
            return set()
        return {i for i, g in enumerate(tgt["boxes"]) if _iou(g, b).max().item() >= 0.5}

    def pgd(d, x, tgt, steps):
        alpha = max(EPS / max(1, steps) * 2.0, 1e-3)
        delta = torch.zeros_like(x, device="cpu").uniform_(-EPS, EPS).to(dev).requires_grad_(True)
        for _ in range(steps):
            loss = d.loss((x + delta).clamp(0, 1), tgt)
            g, = torch.autograd.grad(loss, delta)
            delta = (delta + alpha * g.sign()).clamp(-EPS, EPS).detach().requires_grad_(True)
        return (x + delta).clamp(0, 1).detach()

    out_dir = os.environ.get("ARGUS_RES", "results")
    os.makedirs(out_dir, exist_ok=True)
    journal = os.path.join(out_dir, "e4_int8_%s_%s_%s.jsonl" % (a.det, a.level, a.workload))
    done = set()
    if os.path.exists(journal):
        done = {r["res"] for r in map(json.loads, filter(str.strip, open(journal, encoding="utf8")))}
    for rname, rel in R3.SCALES:
        if rname in done:
            continue
        torch.manual_seed(R3.SEED)
        t0, per_frame = time.time(), []
        for rec in frames:
            x, s = R3.load(rec, rel)
            tgt = R3.targets(rec, s, x.shape, cls)
            if tgt is None:
                continue
            c8, c32 = hits(det8, x, tgt), hits(det32, x, tgt)
            row = [len(tgt["boxes"]), sorted(c8), [], [], [], sorted(c32), []]
            if c8:
                row[2] = sorted(c8 & hits(det8, pgd(det8, x, tgt, 6), tgt))
                row[3] = sorted(c8 & hits(det8, pgd(det8, x, tgt, 20), tgt))
            if c8 or c32:
                xt = pgd(det32, x, tgt, 20)
                row[4] = sorted(c8 & hits(det8, xt, tgt))
                row[6] = sorted(c32 & hits(det32, xt, tgt))
            per_frame.append(row)
        gt = sum(p[0] for p in per_frame)
        c8n = sum(len(p[1]) for p in per_frame)
        c32n = sum(len(p[5]) for p in per_frame)
        R = {k: round(1 - sum(len(p[i]) for p in per_frame) / max(1, c8n), 4)
             for k, i in (("ste6", 2), ("ste20", 3), ("transfer20", 4))}
        out = dict(det=a.det, level=a.level, quant="w8a8-sim", workload=a.workload, res=rname, eps=EPS,
                   frames=len(per_frame), gt=gt, clean_hits=c8n, E=round(1 - c8n / max(1, gt), 4), R=R,
                   R_worst=max(R.values()), fp32_clean_hits=c32n, fp32_E=round(1 - c32n / max(1, gt), 4),
                   fp32_R_pgd20=round(1 - sum(len(p[6]) for p in per_frame) / max(1, c32n), 4),
                   quant_info=info, per_frame=per_frame, secs=round(time.time() - t0, 1))
        with open(journal, "a", encoding="utf8") as jf:
            jf.write(json.dumps(out) + "\n")
        print("e4 %-5s %-12s %-8s %-4s E %.3f (fp32 %.3f) R %s worst %.3f | fp32 R20 %.3f  %.0f s" % (
            a.det, a.level, a.workload, rname, out["E"], out["fp32_E"], R, out["R_worst"], out["fp32_R_pgd20"],
            out["secs"]), flush=True)


def strong(a):
    """E4b: stronger attacks on the INT8 model, to test whether the INT8 gain is gradient masking."""
    sys.path.insert(0, a.bundle)
    import run_gpu
    import measure_rcm2 as M2
    import measure_rcm3 as R3
    from measure_rcm import _iou
    import e3_check as E3
    dev = run_gpu.DEV
    det32 = E3.Yolo(a.level, a.ckdir, dev) if a.det == "yolo" else E3.Frcnn(a.level, a.ckdir, dev, M2, R3)
    det8, det8f = copy.copy(det32), copy.copy(det32)
    det8.m, det8f.m = copy.deepcopy(det32.m), copy.deepcopy(det32.m)
    frames, cls = R3.workload_frames(a.workload, a.frames)
    det32.cls = det8.cls = det8f.cls = cls
    if a.calib_dir:
        import glob
        files = sorted(glob.glob(os.path.join(a.calib_dir, "*.jpg")))[:N_CALIB]
    else:
        import coco_train as CT
        files = [r["file"] for r in CT.subset(N_CALIB)[0]]
    calib = [R3.load(dict(file=f, boxes=[]), 1.0)[0].to(dev) for f in files]
    ex = ("dfl",) if a.det == "yolo" else ()
    first = next(n for n, m in det8f.m.named_modules() if isinstance(m, torch.nn.Conv2d) and not any(e in n for e in ex))
    info = fake_quantize(det8.m, calib, lambda x: det8.boxes(x), exclude=ex)
    info_f = fake_quantize(det8f.m, calib, lambda x: det8f.boxes(x), exclude=ex, act_skip=(first,))
    print(a.det, a.level, "quantized", info, "| diagnostic: float input to", first, flush=True)

    def hits(d, x, tgt):
        b = d.boxes(x)
        if len(b) == 0:
            return set()
        return {i for i, g in enumerate(tgt["boxes"]) if _iou(g, b).max().item() >= 0.5}

    def pgd(d, x, tgt, steps, delta0=None):
        alpha = max(EPS / max(1, steps) * 2.0, 1e-3)
        delta = torch.zeros_like(x, device="cpu").uniform_(-EPS, EPS).to(dev) if delta0 is None else delta0.clone()
        delta.requires_grad_(True)
        for _ in range(steps):
            loss = d.loss((x + delta).clamp(0, 1), tgt)
            g, = torch.autograd.grad(loss, delta)
            delta = (delta + alpha * g.sign()).clamp(-EPS, EPS).detach().requires_grad_(True)
        return (x + delta).clamp(0, 1).detach()

    out_dir = os.environ.get("ARGUS_RES", "results")
    os.makedirs(out_dir, exist_ok=True)
    journal = os.path.join(out_dir, "e4b_strong_%s_%s_%s.jsonl" % (a.det, a.level, a.workload))
    done = set()
    if os.path.exists(journal):
        done = {r["res"] for r in map(json.loads, filter(str.strip, open(journal, encoding="utf8")))}
    for rname, rel in R3.SCALES:
        if rname in done or rname not in a.res.split(","):
            continue
        torch.manual_seed(R3.SEED)
        t0, per_frame = time.time(), []
        for rec in frames:
            x, s = R3.load(rec, rel)
            tgt = R3.targets(rec, s, x.shape, cls)
            if tgt is None:
                continue
            c8, cf = hits(det8, x, tgt), hits(det8f, x, tgt)
            row = [len(tgt["boxes"]), sorted(c8), [], [], [], sorted(cf), []]
            if c8:
                MODE["round"] = "ste"
                row[2] = sorted(c8 & hits(det8, pgd(det8, x, tgt, 100), tgt))
                MODE["round"] = "soft"
                row[3] = sorted(c8 & hits(det8, pgd(det8, x, tgt, 20), tgt))
                MODE["round"] = "ste"
                xt = pgd(det32, x, tgt, 20)
                row[4] = sorted(c8 & hits(det8, pgd(det8, x, tgt, 20, delta0=(xt - x)), tgt))
            if cf:
                MODE["round"] = "ste"
                row[6] = sorted(cf & hits(det8f, pgd(det8f, x, tgt, 20), tgt))
            per_frame.append(row)
        gt = sum(p[0] for p in per_frame)
        c8n = sum(len(p[1]) for p in per_frame)
        cfn = sum(len(p[5]) for p in per_frame)
        R = {k: round(1 - sum(len(p[i]) for p in per_frame) / max(1, c8n), 4)
             for k, i in (("ste100", 2), ("soft20", 3), ("hybrid20", 4))}
        out = dict(det=a.det, level=a.level, quant="w8a8-sim", workload=a.workload, res=rname, eps=EPS,
                   frames=len(per_frame), gt=gt, clean_hits=c8n, E=round(1 - c8n / max(1, gt), 4), R=R,
                   diag_first_input_float=dict(layer=first, clean_hits=cfn, E=round(1 - cfn / max(1, gt), 4),
                                               R_ste20=round(1 - sum(len(p[6]) for p in per_frame) / max(1, cfn), 4)),
                   quant_info=info, per_frame=per_frame, secs=round(time.time() - t0, 1))
        with open(journal, "a", encoding="utf8") as jf:
            jf.write(json.dumps(out) + "\n")
        print("e4b %-5s %-12s %-8s %-4s E %.3f R %s | first-input-float E %.3f R20 %.3f  %.0f s" % (
            a.det, a.level, a.workload, rname, out["E"], R, out["diag_first_input_float"]["E"],
            out["diag_first_input_float"]["R_ste20"], out["secs"]), flush=True)


def fp32strong(a):
    """E4c: FP32 PGD-100 on the same frames, so that the INT8 STE PGD-100 result is compared at equal step count."""
    sys.path.insert(0, a.bundle)
    import run_gpu
    import measure_rcm2 as M2
    import measure_rcm3 as R3
    from measure_rcm import _iou
    import e3_check as E3
    dev = run_gpu.DEV
    det32 = E3.Yolo(a.level, a.ckdir, dev) if a.det == "yolo" else E3.Frcnn(a.level, a.ckdir, dev, M2, R3)
    frames, cls = R3.workload_frames(a.workload, a.frames)
    det32.cls = cls

    def hits(d, x, tgt):
        b = d.boxes(x)
        if len(b) == 0:
            return set()
        return {i for i, g in enumerate(tgt["boxes"]) if _iou(g, b).max().item() >= 0.5}

    def pgd(d, x, tgt, steps):
        alpha = max(EPS / max(1, steps) * 2.0, 1e-3)
        delta = torch.zeros_like(x, device="cpu").uniform_(-EPS, EPS).to(dev)
        delta.requires_grad_(True)
        for _ in range(steps):
            loss = d.loss((x + delta).clamp(0, 1), tgt)
            g, = torch.autograd.grad(loss, delta)
            delta = (delta + alpha * g.sign()).clamp(-EPS, EPS).detach().requires_grad_(True)
        return (x + delta).clamp(0, 1).detach()

    out_dir = os.environ.get("ARGUS_RES", "results")
    os.makedirs(out_dir, exist_ok=True)
    journal = os.path.join(out_dir, "e4c_fp32pgd100_%s_%s_%s.jsonl" % (a.det, a.level, a.workload))
    done = set()
    if os.path.exists(journal):
        done = {r["res"] for r in map(json.loads, filter(str.strip, open(journal, encoding="utf8")))}
    for rname, rel in R3.SCALES:
        if rname in done or rname not in a.res.split(","):
            continue
        torch.manual_seed(R3.SEED)
        t0, per_frame, ms = time.time(), [], []
        for rec in frames:
            x, s = R3.load(rec, rel)
            tgt = R3.targets(rec, s, x.shape, cls)
            if tgt is None:
                continue
            c32 = hits(det32, x, tgt)
            row = [len(tgt["boxes"]), sorted(c32), []]
            if c32:
                t1 = time.time()
                row[2] = sorted(c32 & hits(det32, pgd(det32, x, tgt, 100), tgt))
                ms.append(1000 * (time.time() - t1))
            per_frame.append(row)
        gt = sum(p[0] for p in per_frame)
        cn = sum(len(p[1]) for p in per_frame)
        out = dict(det=a.det, level=a.level, quant="fp32", workload=a.workload, res=rname, eps=EPS, frames=len(per_frame),
                   gt=gt, clean_hits=cn, E=round(1 - cn / max(1, gt), 4),
                   R=dict(pgd100=round(1 - sum(len(p[2]) for p in per_frame) / max(1, cn), 4)),
                   attack_ms_median=round(sorted(ms)[len(ms) // 2], 1) if ms else None,
                   per_frame=per_frame, secs=round(time.time() - t0, 1))
        with open(journal, "a", encoding="utf8") as jf:
            jf.write(json.dumps(out) + "\n")
        print("e4c %-5s %-12s %-8s %-4s E %.3f R100 %.3f  %.0f s" % (a.det, a.level, a.workload, rname, out["E"],
              out["R"]["pgd100"], out["secs"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", choices=("yolo", "frcnn"), default="yolo")
    ap.add_argument("--level", default="dense")
    ap.add_argument("--workload", default="coco")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--bundle", default="")
    ap.add_argument("--ckdir", default="")
    ap.add_argument("--calib_dir", default="", help="smoke tests only; Kaggle runs use COCO train2017")
    ap.add_argument("--job", choices=("main", "strong", "fp32strong"), default="main")
    ap.add_argument("--res", default="high")
    a = ap.parse_args()
    {"strong": strong, "fp32strong": fp32strong}.get(a.job, main)(a)
