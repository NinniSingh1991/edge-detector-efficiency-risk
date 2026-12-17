# Edge detector efficiency risk: result-producing code

This repository holds the experiment scripts, the raw per-frame result files, the frame lists, and the analysis and
audit scripts that turn the raw files into every number reported in the accompanying journal article on pruning,
quantization, resolution and front-end filters for edge object detectors.
Figure and plotting scripts are not included.

The experiments measure the clean error E and the adversarial risk R (the share of cleanly detected objects that an
L-inf PGD attack with eps = 0.004 removes) of efficiency configurations of two edge detectors: Faster R-CNN
MobileNetV3-Large FPN (torchvision, COCO weights) and YOLOv8n (Ultralytics 8.3.40, COCO weights). The configurations
are unstructured pruning with and without fine-tuning, input front ends (JPEG, bit-depth reduction, Gaussian blur),
input resolution and INT8 post-training quantization. Every configuration is attacked adaptively: BPDA and
differentiable surrogates through non-differentiable front ends, and straight-through, soft-rounding, hybrid and
transfer attacks on the quantized models.

## Layout

```
code/                  experiment code (run on two NVIDIA T4 GPUs)
  coco_train.py        COCO train2017 subset for fine-tuning and INT8 calibration (seed 20261204)
  e1_frcnn.py          E1: Faster R-CNN pruning with fine-tuning, then measurement
  e2_yolo.py           E2: YOLOv8n pruning, fine-tuning and front ends, then measurement
  e3_check.py          E3: blur selection check and attacks executed through the deployed pipeline
  e4_int8.py           E4, E4b, E4c: INT8 (W8A8) quantization and the attacks on it
analysis/              analysis scripts and their outputs (bootstrap confidence intervals, contrasts)
audit/audit_ledger.py  recomputes every reported number from the raw result files
results/e1 ... e4c/    raw per-frame result files (one JSON object per line)
data/                  frame lists: <workload>/index.json for KITTI, MOT17 and VisDrone; COCO frame ids
```

## Experiment to result

| Script and job | Result files | Content |
|---|---|---|
| `code/e1_frcnn.py train`, `measure` | `results/e1/rcm3_<workload>_pgd6.jsonl`, `rcm3_<workload>_adaptive.jsonl` | Faster R-CNN levels dense, pruned-50, ft-dense, ft-pruned-50, ft-pruned-75, ft-pruned-82; PGD-6 and identity-BPDA PGD-20 |
| `code/e2_yolo.py train`, `measure` | `results/e2/yolo_<workload>_<attack>.jsonl` | YOLOv8n pruning, fine-tuning and front-end levels; PGD-6, identity-BPDA PGD-20, differentiable-surrogate PGD-20 (JPEG and bit-depth levels only) |
| `code/e3_check.py blurids` | `results/e3/e3_blurids_<workload>_<attack>.jsonl` | dense and blur10 with the indices of clean and surviving objects, for the shared-object comparison |
| `code/e3_check.py exec` | `results/e3/e3_exec_<split>_<workload>_<det>_<level>_<res>_<attack>.jsonl` | attacks executed through the deployed pipeline (8-bit PNG frame, PIL resize, real front end) |
| `code/e4_int8.py --job main` | `results/e4/e4_int8_<det>_<level>_<workload>.jsonl` | INT8 W8A8: STE PGD-6, STE PGD-20, FP32 transfer PGD-20 |
| `code/e4_int8.py --job strong` | `results/e4b/e4b_strong_frcnn_<level>_<workload>.jsonl` | INT8 Faster R-CNN: STE PGD-100, soft-rounding PGD-20, hybrid PGD-20 |
| `code/e4_int8.py --job fp32strong` | `results/e4c/e4c_fp32pgd100_frcnn_<level>_<workload>.jsonl` | FP32 Faster R-CNN PGD-100 on the same frames |

Each line holds one (configuration, workload, resolution) cell with the aggregate counts (`gt`, `clean_hits`,
`survived`), E, R and a `per_frame` list. The `per_frame` entries are:

* `rcm3_*`, `yolo_*`: [ground-truth objects, clean hits, surviving hits] (counts);
* `e3_blurids_*`: [ground-truth objects, indices of clean hits, indices of surviving hits];
* `e3_exec_*`: [ground-truth objects, clean hits, survivors after the executed attack, survivors without 8-bit rounding] (indices); the line also holds `frame_ids`;
* `e4_int8_*`: [ground-truth objects, INT8 clean hits, STE PGD-6 survivors, STE PGD-20 survivors, transfer survivors, FP32 clean hits, FP32 PGD-20 survivors] (indices);
* `e4b_strong_*`: [ground-truth objects, INT8 clean hits, STE PGD-100 survivors, soft-rounding PGD-20 survivors, hybrid PGD-20 survivors, clean hits and STE PGD-20 survivors of the diagnostic model with a float input to the first convolution] (indices);
* `e4c_fp32pgd100_*`: [ground-truth objects, FP32 clean hits, PGD-100 survivors] (indices).

E4 was run with an earlier state of `e4_int8.py` that had only the `main` job. The `strong` and `fp32strong` jobs
were added afterwards for E4b and E4c; `main` itself is unchanged, and the only difference in its output is that
`quant_info` now also lists `act_skip` (empty for `main`).

## Modules from the earlier measurement code

The measurement code (frames, resolution ladder, front ends, BPDA and surrogates, attack settings, hit rule, R and E)
is reused unchanged from the public repository
[NinniSingh1991/ARGUS-edge-video-analytics](https://github.com/NinniSingh1991/ARGUS-edge-video-analytics),
commit `c610c3c8972052b796aac2569ff3a8d52af859d1`. The experiment scripts take the root of a checkout of that
repository as `--bundle` and import from it:

* `run_gpu.py` (device handling, frame-path mapping; it also imports `src/measure_patch.py`, `src/measure_verification.py` and `src/verification.py`);
* `src/measure_rcm.py` (COCO val2017 data and `_iou`);
* `src/measure_rcm2.py` (detector build, front ends, PGD);
* `src/measure_rcm3.py` (workloads, frame loading, resolution ladder, seeds);
* `src/measure_adaptive.py` (differentiable surrogates).

These files are not copied here. The versions used in the runs are identical in content to the files at the commit
above.

## Environment

The runs used two NVIDIA T4 GPUs, Python 3.13, the PyTorch and torchvision of the GPU image, and Ultralytics 8.3.40.
The PyTorch and torchvision version numbers were not recorded.

```
pip install -r requirements.txt
```

`cryptography` is needed only because `run_gpu.py` imports the verification modules of the earlier code.
The analysis scripts need only Python 3 and NumPy. The audit also imports `measure_rcm3.py` of the earlier code
(see below), which needs PyTorch, torchvision and Pillow.

Detector weights:

* Faster R-CNN MobileNetV3-Large FPN, torchvision `COCO_V1` weights, file `fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth`
  (SHA-256 `fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533`); `run_gpu.py` sets `TORCH_HOME` to
  `<bundle>/weights` unless it is already set;
* YOLOv8n, Ultralytics release file `yolov8n.pt` (SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`),
  given to the scripts through `YOLO_WEIGHTS`.

The fine-tuned checkpoints (`mnv3_ft_s00/50/75/82.pt`, `yolov8n_ft_s00/50/75.pt`) are not included; the `train`
jobs below recreate them.

## Datasets and frames

* COCO val2017 (person): the 200 table frames are drawn by `measure_rcm3.coco_frames` (seed 20261024) from
  `<bundle>/src/rcm_data/annotations/instances_val2017.json`, images in `<bundle>/src/rcm_data/val2017/`.
  Their ids are listed in `data/coco/table_frame_ids.txt`.
* COCO val2017 held-out frames for E3: 500 person frames that are not among the 200 table frames, drawn by
  `e3_check.heldout_coco` (seed 20261208); images are read from `$COCO_VAL_DIR`. Their ids are listed in
  `data/coco/heldout_frame_ids.txt` and are also stored in every held-out `e3_exec_*` result line.
* KITTI object (car), MOT17Det (person), VisDrone2019-DET val (car): 200 frames each, listed with their boxes in
  `data/<workload>/index.json` (seed 20261024). The frame files are downloaded by `src/fetch_workloads.py --n 200` of
  the earlier code, which draws the same frames. The index files here keep the file names relative to `<bundle>/src`
  (`../data/<workload>/frames/...`); copy them to `<bundle>/data/<workload>/` if the fetch step is not run.
* COCO train2017: the fine-tuning subset (20,000 images) and the INT8 calibration set (256 images) are drawn by
  `coco_train.subset` (seed 20261204) from the images with at least one non-crowd box. `coco_train.find_coco` looks
  for the dataset under `/kaggle/input` (the layout of the runs); elsewhere, place or link COCO 2017 at
  `/kaggle/input/coco-2017-dataset/coco2017` (with `annotations/` and `train2017/`).

Frames are measured at up to three resolutions: high (scaled to an area of at most 640 x 480 pixels, never
upscaled), mid (0.72 of high, linear) and low (0.50 of high).

## Commands

`B` is the root of the earlier-code checkout, `CK` the checkpoint folder, and `$ARGUS_RES` the folder that receives
the result files (journals are resumable). Workloads are `coco`, `kitti`, `mot17` and `visdrone`.

E1, Faster R-CNN pruning with fine-tuning:

```
python code/e1_frcnn.py train --sparsity 0.0  --out CK
python code/e1_frcnn.py train --sparsity 0.5  --out CK
python code/e1_frcnn.py train --sparsity 0.75 --out CK
python code/e1_frcnn.py train --sparsity 0.82 --out CK
python code/e1_frcnn.py measure --workload coco --bundle B --ckdir CK
```

E2, YOLOv8n levels and front ends (`--attack` in `pgd6`, `identity20`, `diff20`):

```
python code/e2_yolo.py train --sparsity 0.0  --out CK
python code/e2_yolo.py train --sparsity 0.5  --out CK
python code/e2_yolo.py train --sparsity 0.75 --out CK
python code/e2_yolo.py measure --workload coco --attack pgd6 --bundle B --ckdir CK
```

E3, blur check and executed attacks (`--attack` in `pgd6`, `identity20`, `diff20`):

```
python code/e3_check.py blurids --workload coco --attack pgd6 --bundle B
python code/e3_check.py exec --det frcnn --level ft-pruned-75 --res low --attack identity20 --split heldout --frames 500 --bundle B --ckdir CK
python code/e3_check.py exec --det yolo --level jpeg30 --res high --attack diff20 --split table --workload kitti --frames 200 --bundle B --ckdir CK
```

The held-out split covers Faster R-CNN dense and ft-pruned-75, and YOLOv8n dense, ft-pruned-75, jpeg30, bit3 and
blur10, at high and low resolution, with PGD-6 and identity PGD-20, plus diff20 for jpeg30 and bit3 (32 cells).
The table split covers YOLOv8n dense with identity20 and jpeg30 with diff20 at high resolution on all four workloads.

E4, E4b and E4c, INT8 (`--det` in `frcnn`, `yolo`; `--level` in `dense`, `ft-pruned-75`):

```
python code/e4_int8.py --job main --det frcnn --level dense --workload coco --bundle B --ckdir CK
python code/e4_int8.py --job strong --det frcnn --level dense --workload coco --res high --bundle B --ckdir CK
python code/e4_int8.py --job fp32strong --det frcnn --level dense --workload coco --res high --bundle B --ckdir CK
```

In E3 and E4 the Faster R-CNN jobs read the E1 checkpoints and the YOLOv8n jobs the E2 checkpoints through `--ckdir`.

## Recomputing the reported numbers

From the repository root:

```
python analysis/build_ledger.py        # E1 and E2: worst-case R, E, bootstrap CIs, contrasts -> ledger_e1e2.json
python analysis/analyse_e3.py          # E3 -> e3_summary.json
python analysis/analyse_e4.py          # E4 -> e4_summary.json
python analysis/analyse_e4b.py         # E4b -> e4b_summary.json
python analysis/full_precision.py      # unrounded E3, E4, E4b summaries -> *_summary_full.json
python analysis/analyse_e4c.py         # E4c -> e4c_summary_full.json
python analysis/ablation.py            # protocol ablation -> ablation.json
ARGUS_SRC=<checkout>/src python audit/audit_ledger.py
```

Bootstrap intervals use 2,000 frame resamples (stratified by workload when workloads are pooled) with the fixed
seeds stated in each script, so the outputs are reproduced exactly. The outputs are included in `analysis/`.

`audit/audit_ledger.py` recomputes every reported point value from the raw result files with independent code,
checks every reported interval against the saved analysis outputs, and ends with `FAILED: none` (483 checks).
It imports `measure_rcm3.py` from `$ARGUS_SRC` (default: `../ARGUS-edge-video-analytics/src` next to this
repository) to confirm that the held-out frames are disjoint from the 200 COCO table frames; this needs the
COCO val2017 annotation file in `$ARGUS_SRC/rcm_data/annotations/`.

## License

MIT, see `LICENSE`.
