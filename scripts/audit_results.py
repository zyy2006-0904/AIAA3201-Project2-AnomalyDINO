#!/usr/bin/env python3
"""Independently audit 12-class reference manifests and image-level scores."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np


METHODS: Dict[str, Tuple[str, str]] = {
    "anomalydino": ("dinov2_vits14_448", "agnostic_baseline"),
    "multilayer": ("dinov2_vits14_448_layer9+11", "agnostic_multilayer9-11"),
    "bgmask": ("dinov2_vits14_448", "agnostic_bgmask"),
}
SHOTS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)
FEW_SHOT_CATEGORIES = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)
REQUIRED_CATEGORIES = {
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "pipe_fryum",
}
EXPECTED_ROWS = {
    "candle": 200,
    "capsules": 160,
    "cashew": 150,
    "chewinggum": 150,
    "fryum": 150,
    "macaroni1": 200,
    "macaroni2": 200,
    "pcb1": 200,
    "pcb2": 200,
    "pcb3": 201,
    "pcb4": 201,
    "pipe_fryum": 150,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("results/raw_12class"),
        help="Raw 12-class result directory containing results_VisA/",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/aggregate_12class/summary.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/audit_12class.json"),
    )
    parser.add_argument("--tolerance", type=float, default=1e-6)
    return parser.parse_args()


def average_rank_auroc(scores: Iterable[float], labels: Iterable[int]) -> float:
    """AUROC from average ranks, independent of project_pipeline.metrics."""
    score_array = np.asarray(list(scores), dtype=np.float64)
    label_array = np.asarray(list(labels), dtype=np.int64)
    positives = int(label_array.sum())
    negatives = int(label_array.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC undefined for a single label class")

    order = np.argsort(score_array, kind="mergesort")
    sorted_scores = score_array[order]
    ranks = np.empty(score_array.size, dtype=np.float64)
    start = 0
    while start < sorted_scores.size:
        end = start + 1
        while end < sorted_scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end

    rank_sum = float(ranks[label_array == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def result_root(raw_root: Path) -> Path:
    nested = raw_root / "results_VisA"
    return nested if nested.is_dir() else raw_root


def load_measurements(path: Path) -> Dict[str, Tuple[list[float], list[int]]]:
    groups: Dict[str, Tuple[list[float], list[int]]] = {}
    for row in csv.DictReader(path.open(newline="", encoding="utf-8")):
        category = row["Object"]
        scores, labels = groups.setdefault(category, ([], []))
        scores.append(float(row["Anomaly_Score"]))
        labels.append(1 if row["Sample"].startswith("bad/") else 0)
    return groups


def audit_references(root: Path) -> Dict[str, int | list[str]]:
    mismatches: list[str] = []
    leaks: list[str] = []
    count_errors: list[str] = []
    conditions = 0

    for shot in SHOTS:
        for seed in SEEDS:
            for category in FEW_SHOT_CATEGORIES:
                manifests: Dict[str, dict] = {}
                for method, (model_dir, preprocess) in METHODS.items():
                    path = (
                        root
                        / model_dir
                        / f"{shot}-shot_preprocess={preprocess}"
                        / "references"
                        / f"{category}_shot={shot}_seed={seed}.json"
                    )
                    manifests[method] = json.loads(path.read_text(encoding="utf-8"))

                canonical = manifests["anomalydino"]
                references = tuple(canonical["reference_images"])
                calibration = tuple(canonical["calibration_images"])
                for method, manifest in manifests.items():
                    if tuple(manifest["reference_images"]) != references:
                        mismatches.append(f"{category}/{shot}-shot/seed={seed}:{method}")
                    if tuple(manifest["calibration_images"]) != calibration:
                        mismatches.append(
                            f"{category}/{shot}-shot/seed={seed}:{method}:calibration"
                        )
                if len(references) != shot:
                    count_errors.append(f"{category}/{shot}-shot/seed={seed}")
                if set(references) & set(calibration):
                    leaks.append(f"{category}/{shot}-shot/seed={seed}")
                conditions += 1

    return {
        "conditions": conditions,
        "reference_mismatches": mismatches,
        "calibration_leaks": leaks,
        "reference_count_errors": count_errors,
    }


def main() -> None:
    args = parse_args()
    root = result_root(args.raw_root)
    expected = json.loads(args.summary.read_text(encoding="utf-8"))

    measurement_files = 0
    row_count_errors: list[str] = []
    comparisons: Dict[str, Dict[str, dict]] = {}

    for method, (model_dir, preprocess) in METHODS.items():
        comparisons[method] = {}
        for shot in SHOTS:
            seed_means: list[float] = []
            seed_required_means: list[float] = []
            for seed in SEEDS:
                measurements = (
                    root
                    / model_dir
                    / f"{shot}-shot_preprocess={preprocess}"
                    / f"measurements_seed={seed}.csv"
                )
                groups = load_measurements(measurements)
                measurement_files += 1
                counts = {category: len(values[1]) for category, values in groups.items()}
                if counts != EXPECTED_ROWS:
                    row_count_errors.append(str(measurements.relative_to(args.raw_root)))

                per_class = {
                    category: average_rank_auroc(scores, labels)
                    for category, (scores, labels) in groups.items()
                }
                seed_means.append(float(np.mean(list(per_class.values()))))
                seed_required_means.append(
                    float(np.mean([per_class[c] for c in REQUIRED_CATEGORIES]))
                )

            recomputed = float(np.mean(seed_means))
            recomputed_std = float(np.std(seed_means, ddof=1))
            aggregate = expected[method][str(shot)]["mean_classification_au_roc"]
            delta = recomputed - float(aggregate["mean"])
            comparisons[method][str(shot)] = {
                "recomputed_mean": recomputed,
                "recomputed_std": recomputed_std,
                "aggregate_mean": float(aggregate["mean"]),
                "delta": delta,
                "required_six_mean": float(np.mean(seed_required_means)),
                "per_seed": seed_means,
            }

    reference_audit = audit_references(root)
    mean_errors = [
        f"{method}/{shot}: {entry['delta']:+.9f}"
        for method, shots in comparisons.items()
        for shot, entry in shots.items()
        if abs(entry["delta"]) > args.tolerance
    ]

    checks = {
        "measurement_files": measurement_files,
        "measurement_files_expected": len(METHODS) * len(SHOTS) * len(SEEDS),
        "measurement_row_errors": row_count_errors,
        "mean_mismatches": mean_errors,
        **reference_audit,
    }
    passed = not any(
        checks[key]
        for key in (
            "measurement_row_errors",
            "mean_mismatches",
            "reference_mismatches",
            "calibration_leaks",
            "reference_count_errors",
        )
    ) and measurement_files == checks["measurement_files_expected"]

    payload = {
        "status": "pass" if passed else "fail",
        "tolerance": args.tolerance,
        "scope": (
            "Image AUROC and reference protocol for AnomalyDINO, multi-layer, "
            "and background-suppressed variants. Pixel maps and AUPRO are not "
            "recomputed because the committed raw artifact omits .npy maps."
        ),
        "checks": checks,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "checks": checks}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
