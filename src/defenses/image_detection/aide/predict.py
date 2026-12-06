"""Run AIDE on one image directory using an external AIDE checkout."""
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
    parser.add_argument("--repo-root", type=Path, required=True, help="AIDE source checkout.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.repo_root.resolve()))
    from data.dct import DCT_base_Rec_Module
    from models.AIDE import AIDE

    model = AIDE(None, None)
    checkpoint_path = args.checkpoint or args.repo_root / "ckpt" / "sd14_train.pth"
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("model", checkpoint)
    weights = {key.removeprefix("module."): value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()

    dct = DCT_base_Rec_Module()
    tensorize = transforms.ToTensor()
    transform = transforms.Compose([
        transforms.Resize([256, 256]),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    images = sorted(path for path in args.image_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle, torch.inference_mode():
        writer = csv.writer(handle)
        writer.writerow(["image", "logit_difference", "fake_probability"])
        for index, path in enumerate(images, 1):
            with Image.open(path) as image:
                original = tensorize(image.convert("RGB"))
            parts = dct(original)
            tensor = torch.stack([transform(part) for part in (*parts, original)]).unsqueeze(0).to(device)
            logits = model(tensor)[0]
            difference = float((logits[1] - logits[0]).item())
            probability = float(torch.sigmoid(torch.tensor(difference, dtype=torch.float64)).item())
            writer.writerow([path.name, repr(difference), repr(probability)])
            handle.flush()
            if index % 20 == 0:
                print(f"{index}/{len(images)}", flush=True)
    print(f"Wrote {len(images)} rows to {args.output}")


if __name__ == "__main__":
    main()
