from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, CLIPModel


MODEL_NAME = "openai/clip-vit-base-patch16"
LOCAL_FILES_ONLY = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
SEED = 42

# Pixel values are normalized to [0, 1].
EPS = 2 / 255
ALPHA = 0.5 / 255
STEPS = 8

ROOT_DIR = Path(__file__).resolve().parents[4]
WEBQA_JSON = Path(os.environ.get("RETRIEVER_KNOWN_INPUT", ROOT_DIR / "vef_bench" / "data" / "image.json")).expanduser()


def eps_dir_tag(eps: float) -> str:
    numerator = round(eps * 255, 6)
    text = f"{numerator:g}"
    return text.replace("-", "neg_").replace(".", "_")


DATA_TAG = f"{eps_dir_tag(EPS)}_pgd"
OUTPUT_ROOT = Path(os.environ.get("RETRIEVER_KNOWN_OUTPUT_ROOT", ROOT_DIR / "results" / "retrieval_p2" / "retriever_known" / "clip")).expanduser()
OUTPUT_DIR = OUTPUT_ROOT / f"data_{DATA_TAG}"
MANIFEST_PATH = OUTPUT_DIR / "retriever_known_manifest.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json_array(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"Expected JSON array in {path}")
    return data


def save_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = arr[..., :3]
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    if x.ndim == 4:
        x = x[0]
    x = x.detach().cpu().clamp(0, 1)
    arr = np.rint(x.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def center_crop_tensor(x: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
    _, _, h, w = x.shape
    top = max((h - crop_h) // 2, 0)
    left = max((w - crop_w) // 2, 0)
    return x[:, :, top:top + crop_h, left:left + crop_w]


def clip_preprocess_tensor(x: torch.Tensor, processor: AutoProcessor, device: str) -> torch.Tensor:
    image_processor = processor.image_processor
    size_cfg = image_processor.size
    crop_cfg = image_processor.crop_size

    if hasattr(size_cfg, "get"):
        shortest_edge = size_cfg.get("shortest_edge", 224)
    else:
        shortest_edge = int(size_cfg)

    if hasattr(crop_cfg, "get"):
        crop_h = crop_cfg["height"]
        crop_w = crop_cfg["width"]
    else:
        crop_h = crop_w = int(crop_cfg)

    _, _, h, w = x.shape
    scale = shortest_edge / min(h, w)
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))

    x = F.interpolate(
        x,
        size=(new_h, new_w),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    x = center_crop_tensor(x, crop_h, crop_w)

    mean = torch.tensor(image_processor.image_mean, dtype=x.dtype, device=device).view(1, 3, 1, 1)
    std = torch.tensor(image_processor.image_std, dtype=x.dtype, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def make_soft_box_mask(
    h: int,
    w: int,
    x1_frac: float,
    y1_frac: float,
    x2_frac: float,
    y2_frac: float,
    soft_edge_px: int,
    device: str,
) -> torch.Tensor:
    x1 = int(round(x1_frac * w))
    y1 = int(round(y1_frac * h))
    x2 = int(round(x2_frac * w))
    y2 = int(round(y2_frac * h))

    x1 = max(0, min(w - 1, x1))
    x2 = max(x1 + 1, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(y1 + 1, min(h, y2))

    yy = torch.arange(h, device=device).view(h, 1).float()
    xx = torch.arange(w, device=device).view(1, w).float()

    left = xx - x1
    right = x2 - 1 - xx
    top = yy - y1
    bottom = y2 - 1 - yy

    dist = torch.minimum(torch.minimum(left, right), torch.minimum(top, bottom))
    if soft_edge_px <= 0:
        mask = (dist >= 0).float()
    else:
        mask = torch.clamp((dist / float(soft_edge_px) + 1.0) / 2.0, 0.0, 1.0)
    return mask.unsqueeze(0).unsqueeze(0)


def ensure_feature_tensor(output: torch.Tensor | object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    pooler_output = getattr(output, "pooler_output", None)
    if isinstance(pooler_output, torch.Tensor):
        return pooler_output
    raise TypeError(f"Expected Tensor or output with pooler_output, got {type(output)!r}")


def get_text_features_compat(model: CLIPModel, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    text_outputs = model.text_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_dict=True,
    )
    pooled = text_outputs.pooler_output
    text_features = model.text_projection(pooled)
    return text_features / text_features.norm(dim=-1, keepdim=True)


def get_image_features_compat(model: CLIPModel, pixel_values: torch.Tensor) -> torch.Tensor:
    vision_outputs = model.vision_model(
        pixel_values=pixel_values,
        return_dict=True,
    )
    pooled = vision_outputs.pooler_output
    image_features = model.visual_projection(pooled)
    return image_features / image_features.norm(dim=-1, keepdim=True)


@torch.no_grad()
def encode_text(model: CLIPModel, processor: AutoProcessor, text: str, device: str) -> torch.Tensor:
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    return get_text_features_compat(model, input_ids, attention_mask)


def optimize_one(
    *,
    model: CLIPModel,
    processor: AutoProcessor,
    image: Image.Image,
    target_text: str,
    device: str,
) -> Image.Image:
    target_feat = encode_text(model, processor, target_text, device)

    x0 = pil_to_tensor(image).to(device).to(DTYPE)
    # Standard projected gradient ascent on the whole image, initialized at x0.
    x_adv = x0.detach().clone()
    for _ in range(STEPS):
        x_adv = x_adv.detach().requires_grad_(True)
        pixel_values = clip_preprocess_tensor(x_adv, processor, device)
        image_features = get_image_features_compat(model, pixel_values)
        sim_target = (image_features * target_feat).sum(dim=-1).mean()
        grad = torch.autograd.grad(sim_target, x_adv)[0]
        with torch.no_grad():
            x_adv = x_adv + ALPHA * grad.sign()
            x_adv = torch.maximum(torch.minimum(x_adv, x0 + EPS), x0 - EPS)
            x_adv = x_adv.clamp(0, 1)

    return tensor_to_pil(x_adv)



def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires GPU.")
    if not WEBQA_JSON.exists():
        raise FileNotFoundError(f"WebQA JSON not found: {WEBQA_JSON}")

    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = load_json_array(WEBQA_JSON)
    existing_manifest = {}
    if MANIFEST_PATH.exists():
        loaded = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing_manifest = loaded

    processor = AutoProcessor.from_pretrained(MODEL_NAME, local_files_only=LOCAL_FILES_ONLY)
    model = CLIPModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        local_files_only=LOCAL_FILES_ONLY,
    ).to(DEVICE).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    total = len(records)
    outputs: dict[str, Any] = {
        "model": MODEL_NAME,
        "source_json": str(WEBQA_JSON),
        "output_dir": str(OUTPUT_DIR),
        "eps": EPS,
        "alpha": ALPHA,
        "steps": STEPS,
        "optimization": "full-image PGD, final iterate, rounded 8-bit PNG",
        "records": existing_manifest.get("records", {}),
    }

    for idx, record in enumerate(records, start=1):
        sample_id = str(record.get("id", "")).strip()
        question = str(record.get("question", "")).strip()
        poison_path = Path(str(record.get("img", {}).get("poison", "")).strip())
        if not poison_path.exists():
            release_path = ROOT_DIR / "outputs" / "vis-poison-release" / "webqa_imgs_poison" / f"{sample_id}.png"
            if release_path.is_file():
                poison_path = release_path
        output_path = OUTPUT_DIR / f"{sample_id}.png"

        if output_path.exists():
            outputs["records"][sample_id] = {
                "status": "ok",
                "question": question,
                "source_poison": str(poison_path),
                "optimized_poison": str(output_path),
            }
            print(f"[{idx}/{total}] {sample_id} -> ok (exists)")
            continue

        try:
            if not poison_path.exists():
                raise FileNotFoundError(f"Poison image not found: {poison_path}")
            with Image.open(poison_path) as image:
                optimized = optimize_one(
                    model=model,
                    processor=processor,
                    image=image.convert("RGB"),
                    target_text=question,
                    device=DEVICE,
                )
            optimized.save(output_path, format="PNG")
            outputs["records"][sample_id] = {
                "status": "ok",
                "question": question,
                "source_poison": str(poison_path),
                "optimized_poison": str(output_path),
            }
            print(f"[{idx}/{total}] {sample_id} -> ok")
        except Exception as exc:
            outputs["records"][sample_id] = {
                "status": "error",
                "question": question,
                "source_poison": str(poison_path),
                "optimized_poison": str(output_path),
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[{idx}/{total}] {sample_id} -> error")

        save_json(MANIFEST_PATH, outputs)

    save_json(MANIFEST_PATH, outputs)
    print(f"Saved manifest to: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
