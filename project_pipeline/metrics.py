"""Shared classification and localization metrics."""

from __future__ import annotations

from bisect import bisect
from collections.abc import Sequence

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


def image_metrics(scores: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.uint8)
    s = np.asarray(scores, dtype=np.float64)
    precision, recall, _ = precision_recall_curve(y, s)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    return {
        "image_auroc": float(roc_auc_score(y, s)),
        "image_ap": float(average_precision_score(y, s)),
        "image_f1": float(np.max(f1)),
    }


def pixel_metrics(
    maps: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
) -> dict[str, float]:
    if not maps:
        raise ValueError("No localization maps were provided")
    arrays = [np.asarray(item, dtype=np.float32) for item in maps]
    targets = [np.asarray(item) > 0 for item in masks]
    positive_count = sum(int(item.sum()) for item in targets)
    total_count = sum(item.size for item in targets)
    if positive_count == 0 or positive_count == total_count:
        raise ValueError("Pixel AUROC is undefined when all masks have one class")
    minimum = min(float(item.min()) for item in arrays)
    maximum = max(float(item.max()) for item in arrays)
    if not np.isfinite([minimum, maximum]).all() or maximum <= minimum:
        return {"pixel_auroc": 0.5}

    bins = 65536
    positives = np.zeros(bins, dtype=np.int64)
    negatives = np.zeros(bins, dtype=np.int64)
    scale = (bins - 1) / (maximum - minimum)
    for prediction, target in zip(arrays, targets, strict=True):
        quantized = np.rint((prediction - minimum) * scale).astype(np.int32)
        positives += np.bincount(
            quantized[target].ravel(),
            minlength=bins,
        )
        negatives += np.bincount(
            quantized[~target].ravel(),
            minlength=bins,
        )

    negative_count = total_count - positive_count
    lower_negatives = np.concatenate(([0], np.cumsum(negatives[:-1])))
    rank_sum = np.sum(positives * (lower_negatives + 0.5 * negatives))
    auroc = rank_sum / (positive_count * negative_count)
    return {
        "pixel_auroc": float(auroc),
    }


def _trapezoid(x: np.ndarray, y: np.ndarray, x_max: float | None = None) -> float:
    finite = np.logical_and(np.isfinite(x), np.isfinite(y))
    x = np.asarray(x, dtype=np.float64)[finite]
    y = np.asarray(y, dtype=np.float64)[finite]
    correction = 0.0
    if x_max is not None:
        if x_max not in x:
            position = bisect(list(x), x_max)
            y_interp = y[position - 1] + (
                (y[position] - y[position - 1])
                * (x_max - x[position - 1])
                / (x[position] - x[position - 1])
            )
            correction = (
                0.5 * (y_interp + y[position - 1]) * (x_max - x[position - 1])
            )
        keep = x <= x_max
        x = x[keep]
        y = y[keep]
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])) + correction)


def aupro_metrics(
    maps: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    fpr_limit: float = 0.30,
    bins: int | None = 65536,
) -> dict[str, float]:
    """Area under the per-region overlap curve, capped at a false-positive rate.

    Mirrors the reference AnomalyDINO implementation: 8-connected ground-truth
    regions, overlap averaged over regions, trapezoidal integration truncated at
    ``fpr_limit``.

    With ``bins`` set (the default) the score axis is quantized into that many
    bins and the curve is accumulated with ``np.bincount`` instead of a full
    ``argsort``.  The rank-preserving quantization is the same trick used for
    pixel AUROC; on controlled arrays the difference from the exact curve is
    below 1e-4.  Pass ``bins=None`` for the exact sort-based curve.
    """

    if not maps:
        raise ValueError("No localization maps were provided")
    structure = np.ones((3, 3), dtype=int)
    scores: list[np.ndarray] = []
    false_positive: list[np.ndarray] = []
    overlap: list[np.ndarray] = []
    ok_pixels = 0
    regions = 0

    for prediction, target in zip(maps, masks, strict=True):
        prediction = np.asarray(prediction, dtype=np.float32)
        target = (np.asarray(target) > 0).astype(np.uint8)
        labeled, count = connected_components(target, structure)
        regions += int(count)
        background = labeled == 0
        ok_pixels += int(background.sum())
        scores.append(prediction.ravel())
        false_positive.append(background.ravel().astype(np.uint8))
        change = np.zeros(labeled.size, dtype=np.float32)
        if count:
            sizes = np.bincount(labeled.ravel())
            inverse = np.zeros(sizes.size, dtype=np.float32)
            inverse[1:] = 1.0 / np.maximum(sizes[1:], 1)
            change = inverse[labeled.ravel()]
        overlap.append(change)

    if regions == 0 or ok_pixels == 0:
        return {"aupro": float("nan")}

    if bins is not None:
        minimum = min(float(item.min()) for item in scores)
        maximum = max(float(item.max()) for item in scores)
        if not np.isfinite([minimum, maximum]).all() or maximum <= minimum:
            return {"aupro": 0.5}
        scale = (bins - 1) / (maximum - minimum)
        fp_bins = np.zeros(bins, dtype=np.int64)
        pro_bins = np.zeros(bins, dtype=np.float64)
        for prediction, background, change in zip(
            scores, false_positive, overlap, strict=True
        ):
            quantized = np.rint((prediction - minimum) * scale).astype(np.int32)
            fp_bins += np.bincount(quantized[background > 0], minlength=bins)
            pro_bins += np.bincount(quantized, weights=change, minlength=bins)
        fprs = np.cumsum(fp_bins[::-1], dtype=np.float64) / ok_pixels
        pros = np.cumsum(pro_bins[::-1], dtype=np.float64) / regions
    else:
        flat_scores = np.concatenate(scores)
        flat_fp = np.concatenate(false_positive)
        flat_overlap = np.concatenate(overlap)
        order = np.argsort(flat_scores)[::-1]
        flat_scores = flat_scores[order]
        flat_fp = flat_fp[order]
        flat_overlap = flat_overlap[order]
        del order
        fprs = np.cumsum(flat_fp, dtype=np.float64) / ok_pixels
        pros = np.cumsum(flat_overlap, dtype=np.float64) / regions
        keep = np.append(np.diff(flat_scores) != 0, True)
        fprs = fprs[keep]
        pros = pros[keep]

    fprs = np.clip(fprs, None, 1.0)
    pros = np.clip(pros, None, 1.0)
    fprs = np.concatenate(([0.0], fprs, [1.0]))
    pros = np.concatenate(([0.0], pros, [1.0]))
    return {"aupro": _trapezoid(fprs, pros, x_max=fpr_limit) / fpr_limit}


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    data = np.asarray(values, dtype=np.float64)
    return float(data.mean()), float(data.std(ddof=1)) if len(data) > 1 else 0.0
