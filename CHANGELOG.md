# Integration Changelog

## Final consistency and audit pass

- Corrected the VisA test-normal total from 912 to 962.
- Replaced stale "AUPRO not reported" documentation with the implemented
  0.30-FPR protocol.
- Added the mandatory six-category result tables to the README.
- Clarified the six-versus-twelve-category differences and the single
  slightly-negative multi-layer seed pair instead of claiming a tie.
- Aligned the documented PyTorch/torchvision versions with the reported
  environment and added `requirements-cuda.txt` for the exact FAISS backend.
- Updated `scripts/run_project.sh` to select CPU/GPU FAISS by shot count
  instead of forcing CPU for every run.
- Added `scripts/audit_results.py`, which independently recalculates image
  AUROC from the committed measurement CSVs and verifies all 144 reference
  conditions.
- Added AUPRO regression tests and refreshed the Chinese project summary.

## Twelve-category rerun, AUPRO, and a second improvement

- Extended every method from the six required VisA categories to all twelve
  (`macaroni1`, `macaroni2`, `pcb1`-`pcb4` added).
- Added `aupro_metrics` to `project_pipeline/metrics.py`: 8-connected regions,
  per-region overlap, 0.30 FPR limit. The default path uses a 65,536-bin
  histogram instead of a full `argsort`; it agrees with the reference
  `compute_pro` implementation to 2e-8 and is about 7x faster.
- `rescore_anomalydino_448.py` and the template baseline now emit AUPRO
  alongside pixel AUROC.
- Added a reference-side background-suppression variant (`--mask_ref_images`):
  the PCA foreground mask is applied to the memory bank, not only to test
  images.
- Moved the 8-shot FAISS search from CPU to GPU. The 65k-patch bank made
  brute-force CPU search the bottleneck (9.3 s/image vs 0.3 s/image); exact L2
  results are unchanged.
- Added optional extensions: `project_pipeline/autoencoder.py`,
  `scripts/run_autoencoder.py`, `scripts/run_anomalyclip.py`, and
  `scripts/make_anomalyclip_meta.py`.
- Regenerated the report PDF from the twelve-category aggregates with three
  metric blocks (image AUROC, 448-pixel AUROC, AUPRO).

## Multi-channel Part 1 baseline

- Integrated RGB, grayscale, gradient, and SSIM difference channels from the
  teammate implementation.
- Kept `global` closest-template selection as the compliant default.
- Added `per_pixel` multi-template matching as an explicit ablation instead of
  silently changing the task definition.
- Standardized score aggregation to the 99.5th percentile.
- Retained Gaussian smoothing and 3x3 morphological cleanup.
- Added full-frame evaluation by default; 32-pixel border cropping is optional.

## Faster and more consistent evaluation

- Added a vectorized OpenCV Gaussian SSIM implementation.
- Added a 448-pixel in-memory rescorer for saved AnomalyDINO patch maps.
- Added a 16-bit rank-histogram pixel AUROC with sub-0.001 error on controlled
  arrays.
- Removed expensive optional pixel-AP/F1 sorting from the experiment hot path.
- Aggregate output now reads 448-pixel rescored metrics when available.

## Tests and reproducibility

- Added project-level tests for global template selection, metric correctness,
  quantized pixel AUROC agreement, and sample-standard-deviation behavior.
- Preserved exact reference filenames and calibration exclusions.
- Added a reproducible Part 1 ablation script.

## Verified score changes

- Part 1 image AUROC improved from 51.46/52.79/54.52/56.27 to
  56.37/57.59/58.22/60.71 at 1/2/4/8 shots.
- AnomalyDINO image AUROC is unchanged at the protocol level:
  94.61/95.33/96.15/96.62.
- At 448-pixel localization, AnomalyDINO reaches
  98.08/98.21/98.36/98.46, matching the teammate's reported scale.
- Multi-layer fusion improves image AUROC to
  94.99/95.75/96.56/97.04 with a small localization trade-off.
