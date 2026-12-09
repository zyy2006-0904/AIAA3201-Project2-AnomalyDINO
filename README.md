# AIAA 3201 Project 2: Few-Shot Industrial Visual Anomaly Detection

This repository reproduces and extends AnomalyDINO on the six VisA
categories required by the course project:

`candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, and `pipe_fryum`.

Project repository:
`https://github.com/zyy2006-0904/AIAA3201-Project2-AnomalyDINO`.

Team: Yifei Zhang and Yiyang Zhang.

The rationale for merging the two team implementations is documented in
[`INTEGRATION.md`](INTEGRATION.md) and [`CHANGELOG.md`](CHANGELOG.md).

The project contains:

1. The required normal-only template-difference baseline.
2. A faithful AnomalyDINO reproduction using DINOv2 ViT-S/14 at 448 pixels.
3. A controlled multi-layer DINOv2 improvement and a documented
   background-suppression negative result.
4. Image AUROC, 448-pixel localization AUROC, and 0.30-FPR AUPRO over
   three seeds.
5. A single-image demo with anomaly score, OK/NG decision, and heatmap.

## Data

The class dataset is read-only. `scripts/prepare_visa_symlinks.py` creates the
official `VisA_pytorch/1cls` layout using symlinks, so the original 1.9 GB image
archive is not duplicated.

For each category, the first 20 lexicographically sorted normal training images
are reserved for threshold calibration. They are excluded from every few-shot
reference selection to avoid leakage. The selected filenames are saved in each
run directory.

```bash
python scripts/prepare_visa_symlinks.py
```

## Environment

The reported runs used Python 3.10.12, PyTorch 2.6.0 with CUDA 12.4,
torchvision 0.21.0, and FAISS-GPU 1.14.1 on an NVIDIA RTX A6000. The public
`requirements.txt` uses the same PyTorch/torchvision versions with a CPU FAISS
wheel so the project remains installable without a CUDA toolchain.
DINOv2 weights are downloaded by `torch.hub`.

For the exact GPU-FAISS environment, use `requirements-cuda.txt` instead.
CPU and GPU FAISS return the same exact L2 neighbors, so the metrics do not
change; only index construction and search time differ.

```bash
pip install -r requirements.txt
```

For the exact reported CUDA environment:

```bash
pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-cuda.txt
```

## Official AnomalyDINO

Clone and patch the official repository:

```bash
git clone --depth 1 https://github.com/dammsi/AnomalyDINO.git code/AnomalyDINO
python scripts/patch_official_anomalydino.py code/AnomalyDINO
```

The reported experiment uses AnomalyDINO commit
`dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`.

The patch:

- Restricts VisA evaluation to the six required categories.
- Excludes the first 20 calibration images from reference sampling.
- Saves exact reference filenames for auditability.
- Stores patch maps instead of full-resolution TIFFs. Pixel localization scores
  are computed by resizing ground-truth masks to the patch grid. This is
  disk-safe on the shared server and evaluates every test image, including
  normal images with all-zero masks.

Run the official baseline:

```bash
python run_anomalydino.py \
  --dataset VisA \
  --model_name dinov2_vits14 \
  --data_root data/VisA_pytorch/1cls \
  --shots 1 2 4 8 \
  --num_seeds 3 \
  --preprocess agnostic \
  --resolution 448 \
  --eval_segm \
  --faiss_on_cpu \
  --tag baseline
```

Run the improvement, which fuses the normalized patch features from blocks 9
and 11 before nearest-neighbor retrieval:

```bash
python run_anomalydino.py \
  --dataset VisA \
  --model_name dinov2_vits14 \
  --data_root data/VisA_pytorch/1cls \
  --shots 1 2 4 8 \
  --num_seeds 3 \
  --preprocess agnostic \
  --resolution 448 \
  --layer 9 11 \
  --eval_segm \
  --faiss_on_cpu \
  --tag multilayer9-11
```

## Template Baseline

```bash
python scripts/run_template_baseline.py \
  --data-root data/VisA_pytorch/1cls \
  --output results/template \
  --shots 1 2 4 8 \
  --seeds 0 1 2
```

The integrated baseline uses the same selected references as AnomalyDINO and
fuses four complementary difference maps: RGB, grayscale, gradient magnitude,
and Gaussian SSIM. The primary `global` mode chooses one globally closest
template, exactly matching the handout's wording. The teammate-inspired
`per_pixel` mode is retained as an ablation:

```bash
python scripts/run_template_baseline.py \
  --data-root data/VisA_pytorch/1cls \
  --output results/template_ablation \
  --shots 1 2 4 8 --seeds 0 1 2 \
  --template-mode per_pixel --border-crop 32
```

The default score is the 99.5th percentile of the smoothed map. The 95th
percentile of the 20 held-out calibration scores remains the OK/NG threshold.
Full-frame 448-pixel localization is the primary evaluation; border cropping is
not used unless explicitly requested.

## Metrics

- Image AUROC, AP, and F1.
- Full-frame 448-pixel AUROC using a fast 16-bit rank histogram.
- Mean and standard deviation across seeds 0, 1, and 2.
- Equal weighting of category means, as required by the project handout.
- Inference time and peak GPU memory.

**Evaluation frame.** Every method is scored on the complete 448x448 frame: no
border cropping and no per-image score rescaling. AnomalyDINO produces its map
on the patch grid, so the saved maps are resampled to 448 px before scoring; the
template baseline is computed directly at 448 px. Because the frame is identical
for all rows, the comparison in the results table is like-for-like. Excluding a
border margin would raise the baseline's pixel AUROC by several points, which is
why the choice is stated explicitly rather than left implicit.

**AUPRO protocol.** We also report AUPRO, integrated to the official 0.30
false-positive-rate limit. Ground-truth regions use 8-connectivity, overlap is
averaged over regions within each category, and the score axis is quantized to
65,536 bins for tractable full-matrix evaluation.

Test labels are used only for final metric computation. They are not used for
reference selection, thresholds, model selection, or score rescaling.
The histogram-based pixel AUROC preserves rank ordering in 65,536 bins; its
error relative to exact sklearn AUROC is below `0.001` on controlled arrays.

Run the project tests with:

```bash
pytest -q tests
```

## Verified Results

All twelve VisA categories, mean over seeds 0, 1, and 2. Image AUROC (%):

| Method | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| Integrated template difference | 56.2 | 57.7 | 58.0 | 59.8 |
| AnomalyDINO | 88.2 | 90.6 | 92.2 | 93.0 |
| Multi-layer AnomalyDINO | **88.8** | **90.9** | **92.7** | **93.4** |
| Background-suppressed AnomalyDINO | 87.0 | 89.6 | 91.7 | 92.6 |

448-pixel localization AUROC (%):

| Method | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| Integrated template difference | 68.8 | 69.2 | 69.8 | 69.9 |
| AnomalyDINO | 97.8 | 98.0 | 98.2 | 98.4 |
| Multi-layer AnomalyDINO | **97.9** | **98.1** | **98.3** | 98.4 |
| Background-suppressed AnomalyDINO | 97.7 | 98.0 | 98.2 | 98.3 |

AUPRO at a 0.30 false-positive-rate limit (%):

| Method | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| Integrated template difference | 35.1 | 35.2 | 35.9 | 35.6 |
| AnomalyDINO | 92.2 | 93.0 | 93.6 | 94.2 |
| Multi-layer AnomalyDINO | **92.9** | **93.7** | **94.3** | **94.8** |
| Background-suppressed AnomalyDINO | 91.7 | 92.7 | 93.4 | 94.0 |

The mandatory protocol is the six-category subset below. The twelve-category
numbers are an optional extension and are not the required grading scope.

Mandatory six-category image AUROC (%):

| Method | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| Integrated template difference | 56.4 | 57.6 | 58.2 | 60.7 |
| AnomalyDINO | 94.6 | 95.3 | 96.2 | 96.6 |
| Multi-layer AnomalyDINO | **95.0** | **95.7** | **96.6** | **97.0** |
| Background-suppressed AnomalyDINO | 93.5 | 94.3 | 95.8 | 96.4 |

Mandatory six-category 448-pixel AUROC (%):

| Method | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| Integrated template difference | 56.9 | 57.1 | 57.8 | 57.9 |
| AnomalyDINO | **98.1** | **98.2** | **98.4** | **98.5** |
| Multi-layer AnomalyDINO | 98.0 | 98.2 | 98.3 | 98.4 |
| Background-suppressed AnomalyDINO | 98.0 | 98.1 | 98.3 | 98.4 |

Reading the improvements:

- Multi-layer fusion gains 0.3-0.6 image-AUROC points and 0.6-0.7 AUPRO
  points at every shot count. The AUPRO gain is well outside the seed standard
  deviation (<= 0.1), which is why it is the stronger evidence.
- Reference-side background suppression **loses** 0.4-1.2 image-AUROC points.
  It is kept as a documented negative result; the loss concentrates on
  `capsules` (-1.2) and `macaroni1` (-2.1), where the fixed PCA threshold
  removes valid foreground patches from the memory bank.

Optional extensions (different regimes, not comparable with the few-shot rows):

| Method | Regime | Image AUROC | Pixel AUROC | AUPRO |
|---|---|---:|---:|---:|
| Convolutional autoencoder | 200 normal images/class | 65.8 | 80.4 | 60.8 |
| AnomalyCLIP | zero-shot | 82.0 | 95.5 | 89.2 |

The integrated Part 1 raises image AUROC by 3.70-4.91 points over the original
RGB-only baseline on the six required categories. At the fixed calibration
threshold, Part 1 false-positive rate drops from 32.9-35.1% to 7.9-10.6%;
false-negative rate rises from 64.8-70.1% to 80.3-85.1%. The integrated
baseline is deliberately conservative and should be reported as a
false-alarm/recall trade-off.
Detailed means, standard deviations, per-category metrics, failure cases, and
efficiency measurements are under `results/` and `artifacts/`. The twelve-class
run ships 432 reference JSON files and 36 per-image measurement CSVs under
`results/raw_12class/`. Image AUROC is therefore independently recomputable from
the committed raw artifacts:

```bash
python scripts/audit_results.py
```

The audit verifies reference equality across the three AnomalyDINO variants,
calibration exclusion, measurement counts, and every image-AUROC entry for
those variants against the aggregate summary. Pixel maps are intentionally not
committed because the full set is much larger; their per-category and aggregate
AUROC/AUPRO values are included under `results/aggregate_12class/`.

## Optional extensions

Both extensions are optional and use a different regime from the few-shot rows.

```bash
# Convolutional autoencoder: 200 normal images per class, 20 epochs
python scripts/run_autoencoder.py \
  --data-root data/VisA_pytorch/1cls \
  --output results/aggregate_12class/autoencoder.json

# AnomalyCLIP zero-shot: needs the upstream repository and its VisA checkpoint
python scripts/make_anomalyclip_meta.py --data-root data/VisA_pytorch/1cls
python scripts/run_anomalyclip.py \
  --anomalyclip-root /path/to/AnomalyCLIP \
  --data-root data/VisA_pytorch/1cls \
  --checkpoint checkpoints/9_12_4_multiscale_visa/epoch_15.pth \
  --out results/aggregate_12class/anomalyclip.json
```

The upstream `dataset.py` lists only the six required VisA categories. For the
twelve-category run its `generate_class_info("visa")` object list must be
extended to include `macaroni1`, `macaroni2`, and `pcb1`-`pcb4`; otherwise the
dataset raises `KeyError` on the seventh category.

The autoencoder sees two orders of magnitude more normal images than a
few-shot reference set and still trails AnomalyDINO by about 22 image-AUROC
points. AnomalyCLIP needs no reference images at all and is competitive with
one-shot AnomalyDINO.

## Report

`report/AIAA3201_Project2_Report.pdf` is the submitted report, built from the
CVPR LaTeX sources in `report/` (`main.tex`, `cvpr.sty`, `preamble.tex`,
`sec/`, `tables/`, `main.bib`). It is 8 pages of body plus one references page,
inside the 6-8 page limit. Build it with Overleaf (upload the `report/`
directory and set `main.tex` as the main document) or locally with Tectonic:

```bash
cd report
tectonic -X compile main.tex
```

`scripts/make_report_pdf.py` is a ReportLab fallback that renders the same
aggregated CSVs without a TeX installation; it is not the submitted file.

## Demo

```bash
python demo/inspect_image.py \
  --image /path/to/product_image.JPG \
  --category chewinggum \
  --shot 4 \
  --seed 0 \
  --layers 9 11 \
  --output demo_outputs/chewinggum_example
```

The command writes `result.json`, `input.png`, `heatmap.png`, and `overlay.png`.

**Midterm demo recording.** The packaged recording and its four output files
were produced for the midterm presentation: `anomaly_demo_midterm.mp4` and
`midterm_demo_chewinggum_4shot/` inside `anomaly_demo.zip`. They show the
4-shot chewinggum model from the six-category midterm run. The script above is
the final version and works for any category in the twelve-category data root;
the midterm numbers should not be compared with the final twelve-category
tables.

## Acknowledgements

This project uses [AnomalyDINO](https://github.com/dammsi/AnomalyDINO),
[DINOv2](https://github.com/facebookresearch/dinov2), and the
[VisA dataset](https://github.com/amazon-science/spot-diff). Refer to the course
report for full citations and licensing details.
