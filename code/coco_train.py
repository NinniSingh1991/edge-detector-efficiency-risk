"""COCO train2017 subset used for fine-tuning (E1 and E2).

The evaluation frames come from val2017 (and the three other workloads), so the
fine-tuning images never overlap the measured frames. The subset is drawn once with a
fixed seed from all train2017 images that carry at least one non-crowd box."""
import json
import os
import random

import numpy as np
import torch
from PIL import Image

SEED = 20261204


def find_coco():
    for root in ("/kaggle/input/coco-2017-dataset/coco2017", "/kaggle/input/coco-2017-dataset"):
        if os.path.exists(os.path.join(root, "annotations", "instances_train2017.json")):
            return root
    import glob
    hit = glob.glob("/kaggle/input/**/instances_train2017.json", recursive=True)
    if not hit:
        raise SystemExit("COCO train2017 annotations not found")
    return os.path.dirname(os.path.dirname(hit[0]))


def subset(n):
    root = find_coco()
    js = json.load(open(os.path.join(root, "annotations", "instances_train2017.json"), encoding="utf8"))
    cats = sorted(c["id"] for c in js["categories"])
    boxes = {}
    for a in js["annotations"]:
        if a.get("iscrowd", 0):
            continue
        x, y, w, h = a["bbox"]
        if w < 1 or h < 1:
            continue
        boxes.setdefault(a["image_id"], []).append([x, y, x + w, y + h, a["category_id"]])
    files = {im["id"]: im["file_name"] for im in js["images"]}
    ids = random.Random(SEED).sample(sorted(boxes), n)
    recs = [dict(file=os.path.join(root, "train2017", files[i]), boxes=boxes[i]) for i in ids]
    return recs, cats


class Frcnn(torch.utils.data.Dataset):
    """Targets in torchvision form: xyxy pixels, labels = COCO category id."""

    def __init__(self, recs):
        self.recs = recs

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        im = Image.open(r["file"]).convert("RGB")
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
        b = torch.tensor([bb[:4] for bb in r["boxes"]], dtype=torch.float32)
        lab = torch.tensor([bb[4] for bb in r["boxes"]], dtype=torch.int64)
        if random.random() < 0.5:
            x = x.flip(-1)
            w = x.shape[-1]
            b = torch.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1)
        return x, dict(boxes=b, labels=lab)


class Yolo(torch.utils.data.Dataset):
    """Letterboxed to size x size; targets as (class index 0-79, cx, cy, w, h) normalised."""

    def __init__(self, recs, cats, size=640):
        self.recs, self.size = recs, size
        self.idx = {c: k for k, c in enumerate(cats)}

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        im = Image.open(r["file"]).convert("RGB")
        w, h = im.size
        s = self.size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        im = im.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        canvas.paste(im, (0, 0))
        x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)
        b = torch.tensor([bb[:4] for bb in r["boxes"]], dtype=torch.float32) * s
        cls = torch.tensor([self.idx[bb[4]] for bb in r["boxes"]], dtype=torch.float32)
        if random.random() < 0.5:
            x = x.flip(-1)
            b = torch.stack([self.size - b[:, 2], b[:, 1], self.size - b[:, 0], b[:, 3]], 1)
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        t = torch.stack([cls, cx / self.size, cy / self.size, bw / self.size, bh / self.size], 1)
        return x, t


def yolo_collate(batch):
    xs = torch.stack([b[0] for b in batch])
    ts = [torch.cat([torch.full((len(b[1]), 1), float(k)), b[1]], 1) for k, b in enumerate(batch)]
    return xs, torch.cat(ts)
