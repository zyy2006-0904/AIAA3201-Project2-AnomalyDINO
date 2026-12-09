from __future__ import annotations

import os

import cv2
import numpy as np

from project_pipeline.baseline import TemplateBaseline, select_references
from project_pipeline.metrics import (
    aupro_metrics,
    image_metrics,
    mean_std,
    pixel_metrics,
)
from sklearn.metrics import roc_auc_score


def test_global_template_selection_and_metrics(tmp_path):
    rng = np.random.default_rng(0)
    folder = tmp_path
    paths = []
    for index in range(2):
        image = np.full((48, 48, 3), 100 + index, dtype=np.uint8)
        path = folder / f"ref_{index}.png"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        paths.append(str(path))

    test = np.full((48, 48, 3), 101, dtype=np.uint8)
    test[20:25, 20:25] = [250, 10, 10]
    test_path = folder / "test.png"
    cv2.imwrite(str(test_path), cv2.cvtColor(test, cv2.COLOR_RGB2BGR))

    model = TemplateBaseline(size=48, border_crop=0).fit(paths)
    score, anomaly_map, selected = model.predict(str(test_path))
    assert selected == 1
    assert score > 0
    assert anomaly_map.shape == (48, 48)


def test_metrics_and_sample_std():
    image_result = image_metrics([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert image_result["image_auroc"] == 1.0

    prediction = np.zeros((4, 4), dtype=np.float32)
    mask = np.zeros((4, 4), dtype=np.uint8)
    prediction[1:3, 1:3] = 1
    mask[1:3, 1:3] = 1
    assert pixel_metrics([prediction], [mask])["pixel_auroc"] == 1.0

    rng = np.random.default_rng(3)
    predictions = [rng.random((24, 24), dtype=np.float32) for _ in range(5)]
    masks = [rng.random((24, 24)) > 0.8 for _ in range(5)]
    exact = roc_auc_score(
        np.concatenate([mask.ravel() for mask in masks]),
        np.concatenate([prediction.ravel() for prediction in predictions]),
    )
    quantized = pixel_metrics(predictions, masks)["pixel_auroc"]
    assert abs(exact - quantized) < 0.001

    mean, std = mean_std([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert np.isclose(std, 1.0)


def test_aupro_exact_quantized_and_inverted_localization():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[5:9, 6:10] = 1
    mask[20:28, 21:25] = 1
    perfect = mask.astype(np.float32)

    exact = aupro_metrics([perfect], [mask], bins=None)["aupro"]
    quantized = aupro_metrics([perfect], [mask], bins=65536)["aupro"]
    inverted = aupro_metrics([1.0 - perfect], [mask], bins=None)["aupro"]

    assert np.isclose(exact, 1.0)
    assert np.isclose(quantized, exact, atol=1e-4)
    assert np.isclose(inverted, 0.0, atol=1e-4)


def _reference_aupro(maps, masks, fpr_limit=0.30):
    """Independent AUPRO used only by the tests.

    Enumerates every distinct score threshold, recomputes the per-region
    overlap and the false-positive rate from scratch, and integrates the
    curve up to ``fpr_limit``.  It shares no code with ``aupro_metrics``, so a
    bug in the sort-based or quantized path cannot hide behind a helper.
    """
    from scipy import ndimage

    structure = np.ones((3, 3), dtype=int)
    regions = []
    backgrounds = []
    ok_pixels = 0
    for mask in masks:
        target = np.asarray(mask) > 0
        labeled, count = ndimage.label(target, structure=structure)
        regions.append([labeled == index for index in range(1, count + 1)])
        backgrounds.append(~target)
        ok_pixels += int((~target).sum())
    total_regions = sum(len(item) for item in regions)

    thresholds = np.unique(
        np.concatenate([np.asarray(map_, dtype=float).ravel() for map_ in maps])
    )[::-1]
    fprs = [0.0]
    pros = [0.0]
    for threshold in thresholds:
        false_positive = 0
        overlap = 0.0
        for prediction, image_regions, background in zip(
            maps, regions, backgrounds, strict=True
        ):
            predicted = np.asarray(prediction, dtype=float) >= threshold
            false_positive += int((predicted & background).sum())
            for region in image_regions:
                overlap += float((predicted & region).sum()) / float(region.sum())
        fprs.append(false_positive / ok_pixels)
        pros.append(overlap / total_regions)

    curve_fpr = np.append(np.asarray(fprs), 1.0)
    curve_pro = np.append(np.asarray(pros), 1.0)
    if curve_fpr[-1] > fpr_limit:
        index = int(np.searchsorted(curve_fpr, fpr_limit))
        x0, x1 = curve_fpr[index - 1], curve_fpr[index]
        y0, y1 = curve_pro[index - 1], curve_pro[index]
        y_limit = y0 + (y1 - y0) * (fpr_limit - x0) / (x1 - x0)
        curve_fpr = np.append(curve_fpr[:index], fpr_limit)
        curve_pro = np.append(curve_pro[:index], y_limit)
    area = np.sum(
        (curve_pro[1:] + curve_pro[:-1]) * (curve_fpr[1:] - curve_fpr[:-1])
    ) / 2.0
    return float(area / fpr_limit)


def test_aupro_matches_independent_per_region_reference():
    mask = np.zeros((24, 24), dtype=np.uint8)
    mask[3:7, 4:8] = 1  # 4x4 region, found at zero false-positive rate
    mask[15:23, 14:22] = 1  # 8x8 region, never separated from the background
    scores = np.zeros((24, 24), dtype=np.float32)
    scores[3:7, 4:8] = 0.9

    reference = _reference_aupro([scores], [mask])
    exact = aupro_metrics([scores], [mask], bins=None)["aupro"]
    quantized = aupro_metrics([scores], [mask], bins=65536)["aupro"]

    # The curve is (0, 0) -> (0, 0.5) -> (1, 1); its integral up to 0.30 is
    # 0.1725, and 0.1725 / 0.30 = 0.575.
    assert np.isclose(reference, 0.575, atol=1e-9)
    assert np.isclose(exact, reference, atol=1e-6)
    assert np.isclose(quantized, reference, atol=1e-3)
    # Per-region averaging, not pixel weighting: 16 / (16 + 64) = 0.32 would
    # be the pixel-weighted answer for this map.
    assert not np.isclose(exact, 0.32, atol=0.01)


def test_reference_selection_excludes_calibration():
    names = [f"{index:03d}.png" for index in range(40)]
    calibration, references = select_references(names, shot=4, seed=2)
    assert calibration == names[:20]
    assert references == ["028.png", "029.png", "030.png", "031.png"]
    assert not set(calibration) & set(references)
