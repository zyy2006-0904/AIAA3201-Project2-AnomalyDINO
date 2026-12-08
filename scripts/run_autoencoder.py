#!/usr/bin/env python3
"""Optional Part 1 extension: train a compact convolutional autoencoder per class.

The autoencoder is trained on many normal images (``--train-count``, default 200,
taken from the sorted training list after removing the 20 calibration images).
This is a different regime from the few-shot rows and is reported separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from project_pipeline.autoencoder import evaluate_class, list_images
from project_pipeline.baseline import CALIBRATION_COUNT


CATEGORIES = (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--eval-size", type=int, default=448)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runs = []

    for seed in args.seeds:
        for category in args.categories:
            train_dir = args.data_root / category / "train" / "good"
            names = list_images(str(train_dir))
            calibration = names[:CALIBRATION_COUNT]
            print(
                f"[{category}] seed {seed}: training on {args.train_count} images",
                flush=True,
            )
            result = evaluate_class(
                str(args.data_root),
                category,
                calibration=calibration,
                train_count=args.train_count,
                size=args.size,
                eval_size=args.eval_size,
                epochs=args.epochs,
                seed=seed,
            )
            result.pop("records", None)
            runs.append(result)
            print(
                f"{category:12s} image {result['image_auroc'] * 100:6.2f} "
                f"pixel {result['pixel_auroc'] * 100:6.2f} "
                f"AUPRO {result['aupro'] * 100:6.2f} "
                f"(train {result['train_time_s']:.0f}s)",
                flush=True,
            )

    summary = {}
    for seed in args.seeds:
        batch = [row for row in runs if row["seed"] == seed]
        summary[str(seed)] = {
            "image": float(np.mean([row["image_auroc"] for row in batch])),
            "pixel": float(np.mean([row["pixel_auroc"] for row in batch])),
            "aupro": float(np.mean([row["aupro"] for row in batch])),
        }
        print(f"seed {seed}: {summary[str(seed)]}", flush=True)

    args.output.write_text(
        json.dumps(
            {
                "method": "autoencoder",
                "config": {
                    "train_count": args.train_count,
                    "epochs": args.epochs,
                    "size": args.size,
                    "eval_size": args.eval_size,
                },
                "summary": summary,
                "runs": runs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
