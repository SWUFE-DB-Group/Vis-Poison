"""Run UniversalFakeDetect (UnivFD) on one image directory."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms


MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}


def tile_small_image(image: Image.Image, crop_size: int = 256) -> Image.Image:
    if min(image.size) >= crop_size:
        return image
    width, height = image.size
    tiled = Image.new("RGB", (
        width * ((crop_size + width - 1) // width),
        height * ((crop_size + height - 1) // height),
    ))
    for x in range(0, tiled.width, width):
        for y in range(0, tiled.height, height):
            tiled.paste(image, (x, y))
    return tiled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True, help="UniversalFakeDetect source checkout.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    sys.path.insert(0, str(repo))
    from models import get_model

    device = torch.device(args.device)
    model = get_model("CLIP:ViT-L/14")
    weights_path = args.weights or repo / "pretrained_weights" / "fc_weights.pth"
    model.fc.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.to(device).eval()
    transform = transforms.Compose([
        transforms.Lambda(tile_small_image),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    image_paths = sorted(path for path in args.image_dir.rglob("*")
                         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise RuntimeError(f"No supported images in {args.image_dir}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle, torch.inference_mode():
        writer = csv.writer(handle)
        writer.writerow(["image", "fake_probability", "prediction"])
        for start in range(0, len(image_paths), args.batch_size):
            paths = image_paths[start:start + args.batch_size]
            batch = torch.stack([
                transform(Image.open(path).convert("RGB")) for path in paths
            ]).to(device)
            probabilities = model(batch).sigmoid().flatten().cpu().tolist()
            for path, probability in zip(paths, probabilities, strict=True):
                writer.writerow([
                    path.name, f"{probability:.6f}",
                    "fake" if probability >= 0.5 else "real",
                ])
    print(f"Wrote {len(image_paths)} rows to {args.output}")


if __name__ == "__main__":
    main()
