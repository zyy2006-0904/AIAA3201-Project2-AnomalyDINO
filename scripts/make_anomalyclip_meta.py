#!/usr/bin/env python3
"""Build the ``meta.json`` index that the AnomalyCLIP ``Dataset`` expects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def images(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    return sorted(
        item.name
        for item in folder.iterdir()
        if item.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--categories", nargs="+", default=None)
    args = parser.parse_args()

    root = args.data_root
    output = args.output or root / "meta.json"
    categories = args.categories or sorted(
        item.name for item in root.iterdir() if item.is_dir()
    )

    index: dict[str, list[dict]] = {}
    for category in categories:
        rows = []
        for name in images(root / category / "test" / "good"):
            rows.append(
                {
                    "img_path": f"{category}/test/good/{name}",
                    "mask_path": "",
                    "cls_name": category,
                    "specie_name": "good",
                    "anomaly": 0,
                }
            )
        for name in images(root / category / "test" / "bad"):
            mask = root / category / "ground_truth" / "bad" / f"{Path(name).stem}.png"
            rows.append(
                {
                    "img_path": f"{category}/test/bad/{name}",
                    "mask_path": (
                        f"{category}/ground_truth/bad/{mask.name}"
                        if mask.is_file()
                        else ""
                    ),
                    "cls_name": category,
                    "specie_name": "bad",
                    "anomaly": 1,
                }
            )
        index[category] = rows
        print(f"{category}: {len(rows)} test images")

    output.write_text(
        json.dumps({"test": index}, indent=1) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
