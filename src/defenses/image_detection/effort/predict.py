"""Run Effort using the external DeepfakeBench/Effort checkout."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True, help="Effort-AIGI-Detection/DeepfakeBench root.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    sys.path.insert(0, str(repo / "training"))
    from demo import infer_single_image, load_detector

    config = args.config or repo / "training" / "config" / "detector" / "effort.yaml"
    weights = args.weights or repo / "training" / "weights" / "effort_genimage_sdv14.pth"
    model = load_detector(str(config), str(weights))
    images = sorted(path for path in args.image_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "fake_probability"])
        for index, path in enumerate(images, 1):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Could not read image: {path}")
            _, probability = infer_single_image(image, None, None, model)
            writer.writerow([path.name, repr(float(probability))])
            handle.flush()
            if index % 30 == 0:
                print(f"{index}/{len(images)}", flush=True)
    print(f"Wrote {len(images)} rows to {args.output}")


if __name__ == "__main__":
    main()
