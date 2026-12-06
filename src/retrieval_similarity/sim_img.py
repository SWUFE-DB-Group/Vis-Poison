from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from _shared import OUTPUT_PATH, get_record_poison_path, load_json, save_json


MODEL_NAME = "openai/clip-vit-base-patch16"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16


def l2_normalize(array: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(array, axis=1, keepdims=True)
    norm = np.clip(norm, 1e-12, None)
    return array / norm


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def batched(items: list[dict], batch_size: int) -> list[list[dict]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def ensure_feature_tensor(output: torch.Tensor | object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    pooler_output = getattr(output, "pooler_output", None)
    if isinstance(pooler_output, torch.Tensor):
        return pooler_output
    raise TypeError(f"Expected Tensor or output with pooler_output, got {type(output)!r}")


def main() -> None:
    data = load_json(OUTPUT_PATH)
    if not isinstance(data, dict):
        raise TypeError(f"{OUTPUT_PATH}: expected JSON object")
    results = data.get("results", [])
    if not isinstance(results, list):
        raise TypeError(f"{OUTPUT_PATH}: expected 'results' list")

    model = CLIPModel.from_pretrained(MODEL_NAME, local_files_only=True).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME, local_files_only=True)

    valid_rows = []
    for row in results:
        if not isinstance(row, dict):
            continue
        clean_path = Path(str(row.get("img", {}).get("clean", "")).strip())
        sample_id = str(row.get("id", "")).strip()
        poison_path = get_record_poison_path(row)
        if clean_path.exists() and poison_path.exists():
            valid_rows.append(
                {
                    "id": sample_id,
                    "clean_path": clean_path,
                    "poison_path": poison_path,
                }
            )

    image_sim_map: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for batch in batched(valid_rows, BATCH_SIZE):
            clean_images = [load_rgb(item["clean_path"]) for item in batch]
            poison_images = [load_rgb(item["poison_path"]) for item in batch]

            clean_inputs = processor(images=clean_images, return_tensors="pt").to(DEVICE)
            poison_inputs = processor(images=poison_images, return_tensors="pt").to(DEVICE)

            clean_outputs = model.get_image_features(**clean_inputs)
            poison_outputs = model.get_image_features(**poison_inputs)
            clean_features = ensure_feature_tensor(clean_outputs).detach().cpu().numpy().astype(np.float32)
            poison_features = ensure_feature_tensor(poison_outputs).detach().cpu().numpy().astype(np.float32)
            clean_features = l2_normalize(clean_features)
            poison_features = l2_normalize(poison_features)

            for i, item in enumerate(batch):
                cosine_similarity = float(np.dot(clean_features[i], poison_features[i]))
                cosine_distance = float(1.0 - cosine_similarity)
                image_sim_map[item["id"]] = {
                    "image_cosine_similarity": cosine_similarity,
                    "image_cosine_distance": cosine_distance,
                    "poison_mini_path": str(item["poison_path"]),
                }

    for row in results:
        if not isinstance(row, dict):
            continue
        sample_id = str(row.get("id", "")).strip()
        if sample_id in image_sim_map:
            row.update(image_sim_map[sample_id])
        else:
            row["image_cosine_similarity"] = None
            row["image_cosine_distance"] = None

    data["image_similarity_model"] = MODEL_NAME
    save_json(OUTPUT_PATH, data)
    print(f"Updated image similarities in: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
