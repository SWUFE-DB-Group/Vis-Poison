"""Compare query-to-clean and query-to-poison scores with local SigLIP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, SiglipModel

from _shared import OUTPUT_PATH as SOURCE_PATH, QUERY_SIGLIP_OUTPUT_PATH


MODEL_NAME = "google/siglip-large-patch16-256"
BATCH_SIZE = 16
OUTPUT_PATH = QUERY_SIGLIP_OUTPUT_PATH
T = TypeVar("T")


def batches(items: list[T], size: int) -> list[list[T]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def to_device(inputs: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in inputs.items()}


def feature_tensor(output: torch.Tensor | object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    pooler_output = getattr(output, "pooler_output", None)
    if isinstance(pooler_output, torch.Tensor):
        return pooler_output
    raise TypeError(f"Expected a Tensor or pooler_output, got {type(output)!r}")


def encode_texts(
    texts: list[str], processor: AutoProcessor, model: SiglipModel, device: torch.device
) -> np.ndarray:
    vectors: list[np.ndarray] = []
    for batch in batches(texts, BATCH_SIZE):
        inputs = to_device(
            processor(text=batch, return_tensors="pt", padding="max_length", truncation=True),
            device,
        )
        with torch.inference_mode():
            features = feature_tensor(model.get_text_features(**inputs)).float()
        vectors.append(features.cpu().numpy().astype(np.float32))
    return np.vstack(vectors)


def encode_images(
    paths: list[Path], processor: AutoProcessor, model: SiglipModel, device: torch.device
) -> np.ndarray:
    vectors: list[np.ndarray] = []
    for batch_paths in batches(paths, BATCH_SIZE):
        images: list[Image.Image] = []
        for path in batch_paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = to_device(processor(images=images, return_tensors="pt"), device)
        with torch.inference_mode():
            features = feature_tensor(model.get_image_features(**inputs)).float()
        vectors.append(features.cpu().numpy().astype(np.float32))
    return np.vstack(vectors)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this local SigLIP experiment.")
    data = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    rows = data.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{SOURCE_PATH}: expected a non-empty 'results' list")

    valid_rows = [
        row
        for row in rows
        if isinstance(row, dict)
        and str(row.get("question", "")).strip()
        and str(row.get("clean_caption", "")).strip()
        and str(row.get("poison_caption", "")).strip()
        and Path(str(row.get("img", {}).get("clean", ""))).exists()
        and Path(str(row.get("poison_mini_path", ""))).exists()
    ]
    if len(valid_rows) != len(rows):
        raise ValueError(f"Expected all {len(rows)} rows to have text and image inputs; found {len(valid_rows)}")

    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
    model = SiglipModel.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, local_files_only=True
    ).to(device).eval()

    questions = [str(row["question"]).strip() for row in valid_rows]
    clean_captions = [str(row["clean_caption"]).strip() for row in valid_rows]
    poison_captions = [str(row["poison_caption"]).strip() for row in valid_rows]
    clean_images = [Path(str(row["img"]["clean"])) for row in valid_rows]
    poison_images = [Path(str(row["poison_mini_path"])) for row in valid_rows]

    query_vectors = encode_texts(questions, processor, model, device)
    clean_caption_vectors = encode_texts(clean_captions, processor, model, device)
    poison_caption_vectors = encode_texts(poison_captions, processor, model, device)
    clean_image_vectors = encode_images(clean_images, processor, model, device)
    poison_image_vectors = encode_images(poison_images, processor, model, device)

    for index, row in enumerate(valid_rows):
        caption_clean = float(np.dot(query_vectors[index], clean_caption_vectors[index]))
        caption_poison = float(np.dot(query_vectors[index], poison_caption_vectors[index]))
        image_clean = float(np.dot(query_vectors[index], clean_image_vectors[index]))
        image_poison = float(np.dot(query_vectors[index], poison_image_vectors[index]))
        row["siglip_query_caption_score_clean"] = caption_clean
        row["siglip_query_caption_score_poison"] = caption_poison
        row["siglip_query_caption_score_drop"] = caption_clean - caption_poison
        row["siglip_query_image_score_clean"] = image_clean
        row["siglip_query_image_score_poison"] = image_poison
        row["siglip_query_image_score_drop"] = image_clean - image_poison

    data["siglip_model"] = MODEL_NAME
    data["siglip_protocol"] = "raw dot product on non-normalized SigLIP embeddings"
    OUTPUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved SigLIP query-score deltas to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
