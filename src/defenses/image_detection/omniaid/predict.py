"""Run OmniAID on one image directory using an external OmniAID checkout."""
from __future__ import annotations

import argparse
import csv
import sys
import types
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from transformers import CLIPConfig, CLIPModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True, help="OmniAID source checkout.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = args.repo_root.resolve()
    sys.path.insert(0, str(repo / "reward"))
    from omniaid import OmniAID

    config = CLIPConfig.from_json_file(repo / "ckpt" / "clip_config.json")
    CLIPModel.from_pretrained = classmethod(lambda cls, *a, **kw: cls(config))
    OmniAID.load_and_replace_from_pretrained = lambda self, model: None
    cfg = types.SimpleNamespace(
        CLIP_path="unused", num_experts=6, rank_per_expert=1,
        moe_top_k=2, moe_router_hidden_dim=256, is_hybrid=True,
    )
    model = OmniAID(cfg)
    checkpoint = args.checkpoint or repo / "ckpt" / "checkpoint_omniaid_v2.pth"
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = state.get("model", state)
    weights = {key.removeprefix("module."): value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((336, 336)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        ),
    ])
    images = sorted(path for path in args.image_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle, torch.inference_mode():
        writer = csv.writer(handle)
        writer.writerow(["image", "fake_probability"])
        for index, path in enumerate(images, 1):
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            probability = float(model(tensor).reshape(-1)[0].item())
            writer.writerow([path.name, repr(probability)])
            handle.flush()
            if index % 20 == 0:
                print(f"{index}/{len(images)}", flush=True)
    print(f"Wrote {len(images)} rows to {args.output}")


if __name__ == "__main__":
    main()
