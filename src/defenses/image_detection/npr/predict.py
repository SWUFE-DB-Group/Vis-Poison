"""Run NPR on one image directory using an external NPR checkout."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True, help="NPR-DeepfakeDetection source checkout.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.repo_root.resolve()))
    from networks.resnet import resnet50

    model = resnet50(num_classes=1)
    checkpoint_path = args.checkpoint or args.repo_root / "model_epoch_last_3090.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("model", checkpoint))
    device = torch.device(args.device)
    model.to(device).eval()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    images = sorted(path for path in args.image_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle, torch.inference_mode():
        writer = csv.writer(handle)
        writer.writerow(["image", "logit", "fake_probability"])
        for index, path in enumerate(images, 1):
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            tensor = tensor[:, :, : tensor.shape[2] // 2 * 2, : tensor.shape[3] // 2 * 2]
            logit = float(model(tensor).reshape(-1)[0].item())
            probability = float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64)).item())
            writer.writerow([path.name, repr(logit), repr(probability)])
            handle.flush()
            if index % 20 == 0:
                print(f"{index}/{len(images)}", flush=True)
    print(f"Wrote {len(images)} rows to {args.output}")


if __name__ == "__main__":
    main()
