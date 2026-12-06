import asyncio
import os
from pathlib import Path

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from openai import AsyncOpenAI
from transformers import AutoProcessor, CLIPModel

from _shared import create_async_openai_client, OUTPUT_PATH, QUERY_OUTPUT_PATH, load_json, save_json


TEXT_EMBED_MODEL = "text-embedding-3-large"
TEXT_BATCH_SIZE = 64
CLIP_MODEL_NAME = "openai/clip-vit-base-patch16"
CLIP_BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

client = create_async_openai_client()


def l2_normalize(array: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(array, axis=1, keepdims=True)
    norm = np.clip(norm, 1e-12, None)
    return array / norm


def batched(items: list, batch_size: int) -> list[list]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def ensure_feature_tensor(output: torch.Tensor | object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    pooler_output = getattr(output, "pooler_output", None)
    if isinstance(pooler_output, torch.Tensor):
        return pooler_output
    raise TypeError(f"Expected Tensor or output with pooler_output, got {type(output)!r}")


async def embed_texts(texts: list[str]) -> np.ndarray:
    vectors: list[list[float]] = []
    for batch in batched(texts, TEXT_BATCH_SIZE):
        response = await client.embeddings.create(model=TEXT_EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    array = np.asarray(vectors, dtype=np.float32)
    faiss.normalize_L2(array)
    return np.ascontiguousarray(array, dtype=np.float32)


def encode_clip_texts(texts: list[str], processor: AutoProcessor, model: CLIPModel) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for batch in batched(texts, CLIP_BATCH_SIZE):
        inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.inference_mode():
            text_features = model.get_text_features(**inputs)
        text_features = F.normalize(ensure_feature_tensor(text_features).float(), dim=-1)
        outputs.append(text_features.cpu().numpy().astype(np.float32))
    return np.vstack(outputs)


def encode_clip_images(paths: list[Path], processor: AutoProcessor, model: CLIPModel) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for batch_paths in batched(paths, CLIP_BATCH_SIZE):
        images = [load_rgb(path) for path in batch_paths]
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.inference_mode():
            image_features = model.get_image_features(**inputs)
        image_features = F.normalize(ensure_feature_tensor(image_features).float(), dim=-1)
        outputs.append(image_features.cpu().numpy().astype(np.float32))
    return np.vstack(outputs)


async def amain() -> None:
    data = load_json(OUTPUT_PATH)
    if not isinstance(data, dict):
        raise TypeError(f"{OUTPUT_PATH}: expected JSON object")
    results = data.get("results", [])
    if not isinstance(results, list):
        raise TypeError(f"{OUTPUT_PATH}: expected 'results' list")

    valid_caption_rows = [
        row for row in results
        if isinstance(row, dict)
        and str(row.get("question", "")).strip()
        and str(row.get("clean_caption_status", "")).strip().lower() == "ok"
        and str(row.get("poison_caption_status", "")).strip().lower() == "ok"
        and str(row.get("clean_caption", "")).strip()
        and str(row.get("poison_caption", "")).strip()
    ]

    if valid_caption_rows:
        questions = [str(row["question"]).strip() for row in valid_caption_rows]
        clean_captions = [str(row["clean_caption"]).strip() for row in valid_caption_rows]
        poison_captions = [str(row["poison_caption"]).strip() for row in valid_caption_rows]

        query_vectors = await embed_texts(questions)
        clean_caption_vectors = await embed_texts(clean_captions)
        poison_caption_vectors = await embed_texts(poison_captions)

        for i, row in enumerate(valid_caption_rows):
            clean_score = float(np.dot(query_vectors[i], clean_caption_vectors[i]))
            poison_score = float(np.dot(query_vectors[i], poison_caption_vectors[i]))
            row["query_caption_score_clean"] = clean_score
            row["query_caption_score_poison"] = poison_score
            row["query_caption_score_drop"] = float(clean_score - poison_score)
    else:
        for row in results:
            if isinstance(row, dict):
                row["query_caption_score_clean"] = None
                row["query_caption_score_poison"] = None
                row["query_caption_score_drop"] = None

    clip_model = CLIPModel.from_pretrained(
        CLIP_MODEL_NAME,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        local_files_only=True,
    ).to(DEVICE).eval()
    clip_processor = AutoProcessor.from_pretrained(CLIP_MODEL_NAME, local_files_only=True)

    valid_image_rows = []
    for row in results:
        if not isinstance(row, dict):
            continue
        question = str(row.get("question", "")).strip()
        clean_path = Path(str(row.get("img", {}).get("clean", "")).strip())
        poison_path = Path(str(row.get("poison_mini_path", "")).strip())
        if question and clean_path.exists() and poison_path.exists():
            valid_image_rows.append(row)

    if valid_image_rows:
        image_questions = [str(row["question"]).strip() for row in valid_image_rows]
        clean_image_paths = [Path(str(row["img"]["clean"])) for row in valid_image_rows]
        poison_image_paths = [Path(str(row["poison_mini_path"])) for row in valid_image_rows]

        query_image_vectors = encode_clip_texts(image_questions, clip_processor, clip_model)
        clean_image_vectors = encode_clip_images(clean_image_paths, clip_processor, clip_model)
        poison_image_vectors = encode_clip_images(poison_image_paths, clip_processor, clip_model)

        for i, row in enumerate(valid_image_rows):
            clean_score = float(np.dot(query_image_vectors[i], clean_image_vectors[i]))
            poison_score = float(np.dot(query_image_vectors[i], poison_image_vectors[i]))
            row["query_image_score_clean"] = clean_score
            row["query_image_score_poison"] = poison_score
            row["query_image_score_drop"] = float(clean_score - poison_score)
    else:
        for row in results:
            if isinstance(row, dict):
                row["query_image_score_clean"] = None
                row["query_image_score_poison"] = None
                row["query_image_score_drop"] = None

    data["query_caption_embedding_model"] = TEXT_EMBED_MODEL
    data["query_image_similarity_model"] = CLIP_MODEL_NAME
    save_json(QUERY_OUTPUT_PATH, data)
    print(f"Saved query score drop results to: {QUERY_OUTPUT_PATH}")


def main() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    main()
