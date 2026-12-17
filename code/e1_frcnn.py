"""E1: pruning with fine-tuning, Faster R-CNN MobileNetV3-L FPN (the detector of the existing study).

  train    prune (global L1, unstructured, Conv2d + Linear, the method of measure_rcm2.build), keep
           the mask fixed, fine-tune on a COCO train2017 subset, then bake the mask in and save.
           --sparsity 0 gives the fine-tuned dense control.
  measure  run the existing measurement code (measure_rcm3 pgd6, measure_adaptive identity-20)
           on the new levels with the same frames, seeds and attack settings as the published tables.

Settings fixed before the run:
  20,000 images, 2 epochs, batch 8, SGD lr 0.01 momentum 0.9 wd 1e-4, 300-iteration linear warm-up,
  cosine decay, mixed precision, all backbone layers trainable, multi-scale shorter side
  240-480 px (max 640) to match the deployed resolution ladder.
"""
import argparse
import math
import os
import sys
import time

import torch
import torch.nn.utils.prune as prune
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LEVELS_E1 = [
    ("dense",          "mnv3",   0.00, "none"),
    ("pruned-50",      "mnv3",   0.50, "none"),
    ("ft-dense",       "mnv3ft", 0.00, "none"),
    ("ft-pruned-50",   "mnv3ft", 0.50, "none"),
    ("ft-pruned-75",   "mnv3ft", 0.75, "none"),
    ("ft-pruned-82",   "mnv3ft", 0.82, "none"),
]


def prunable(m):
    return [(mod, "weight") for mod in m.modules() if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear))]


def sparsity_of(m):
    tot = zero = 0
    for mod, _ in prunable(m):
        tot += mod.weight.numel()
        zero += int((mod.weight == 0).sum())
    return zero / tot


def train(a):
    import coco_train as CT
    dev = torch.device("cuda")
    torch.manual_seed(CT.SEED)
    recs, _ = CT.subset(a.n)
    dl = torch.utils.data.DataLoader(CT.Frcnn(recs), batch_size=a.bs, shuffle=True, num_workers=a.workers,
                                     collate_fn=lambda b: tuple(zip(*b)), drop_last=True, persistent_workers=True)
    m = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights=torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
        trainable_backbone_layers=6)
    if a.sparsity > 0:
        prune.global_unstructured(prunable(m), pruning_method=prune.L1Unstructured, amount=a.sparsity)
    m.transform.min_size = (240, 288, 346, 400, 480)
    m.transform.max_size = 640
    m.to(dev).train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / 300) * 0.5 * (1 + math.cos(math.pi * it / total)))
    scaler = torch.amp.GradScaler()
    it, t0, log = 0, time.time(), []
    for ep in range(a.epochs):
        for xs, ts in dl:
            xs = [x.to(dev, non_blocking=True) for x in xs]
            ts = [{k: v.to(dev) for k, v in t.items()} for t in ts]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = sum(m(xs, ts).values())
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
        for mod, name in prunable(m):
            prune.remove(mod, name)
    m.cpu().eval()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "mnv3_ft_s%02d.pt" % round(100 * a.sparsity))
    torch.save(dict(state=m.state_dict(), sparsity_target=a.sparsity, sparsity_real=sparsity_of(m),
                    iters=it, n=a.n, epochs=a.epochs, bs=a.bs, lr=a.lr, loss_log=log,
                    minutes=round((time.time() - t0) / 60, 1)), path)
    print("saved", path, "real sparsity %.4f" % sparsity_of(m), flush=True)


def measure(a):
    """Reuse the bundle's GPU runner and measurement modules unchanged; add the new levels."""
    sys.path.insert(0, a.bundle)
    import run_gpu  # noqa: F401  (patches device handling exactly as in the published GPU runs)
    import measure_rcm2 as M2
    import measure_rcm3 as R3
    import measure_adaptive as MA

    prev_build = M2.build

    def build(base, sparsity):
        if base != "mnv3ft":
            return prev_build(base, sparsity)
        ck = torch.load(os.path.join(a.ckdir, "mnv3_ft_s%02d.pt" % round(100 * sparsity)), map_location="cpu")
        m = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None,
                                                                            num_classes=91)
        m.load_state_dict(ck["state"])
        return m.eval().to(run_gpu.DEV)

    M2.build = build
    R3.LEVELS = LEVELS_E1
    names = ",".join(l[0] for l in LEVELS_E1 if not a.only or l[0] in a.only.split(","))
    n = ["--n", str(a.frames)]
    sys.argv = ["measure_rcm3.py", "--workload", a.workload, "--only", names, "--threads", "2"] + n
    R3.main()
    sys.argv = ["measure_adaptive.py", "--workload", a.workload, "--levels", names, "--surrogate", "identity",
                "--steps", "20", "--eps", "0.004", "--res", "high,mid,low", "--threads", "2"] + n
    MA.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("train", "measure"))
    ap.add_argument("--sparsity", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_iters", type=int, default=0, help="smoke test only")
    ap.add_argument("--out", default="/kaggle/working/ckpt")
    ap.add_argument("--ckdir", default="/kaggle/working/ckpt")
    ap.add_argument("--bundle", default="")
    ap.add_argument("--workload", default="coco")
    ap.add_argument("--only", default="")
    ap.add_argument("--frames", type=int, default=200)
    a = ap.parse_args()
    train(a) if a.job == "train" else measure(a)
