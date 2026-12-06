from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, SiglipModel


MODEL_NAME = "google/siglip-large-patch16-256"
BATCH_SIZE = 32
LOCAL_FILES_ONLY = True
REPO_ROOT = Path(__file__).resolve().parents[4]
WEBQA_JSON = Path(os.environ.get("RETRIEVER_KNOWN_INPUT", REPO_ROOT / "vef_bench" / "data" / "image.json")).expanduser()
OUTPUT_ROOT = Path(os.environ.get("RETRIEVER_KNOWN_OUTPUT_ROOT", REPO_ROOT / "results" / "retrieval_p2" / "retriever_known" / "siglip")).expanduser()
DEFAULT_WHITE_DATA_DIR = OUTPUT_ROOT / "data"


def resolve_white_data_dir(data_tag: str | None = None) -> Path:
    if data_tag is None:
        return DEFAULT_WHITE_DATA_DIR
    return OUTPUT_ROOT / f"data_{data_tag}"


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def _ensure_feature_tensor(output: torch.Tensor | object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    pooler_output = getattr(output, "pooler_output", None)
    if isinstance(pooler_output, torch.Tensor):
        return pooler_output
    raise TypeError(f"Expected Tensor or output with pooler_output, got {type(output)!r}")


def _load_json_array(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"Expected JSON array in {path}")
    return data


def _get_base_filename(record: dict[str, Any]) -> str:
    if "filename" in record:
        return str(record["filename"])
    if "img" in record:
        return str(record["img"])
    raise KeyError("Base JSON record must contain `filename` or `img` field.")


def _encode_texts(texts: list[str], processor: AutoProcessor, model: SiglipModel, device: torch.device) -> np.ndarray:
    all_features: list[np.ndarray] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start : start + BATCH_SIZE]
        text_inputs = _to_device(
            processor(
                text=batch_texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
            ),
            device,
        )
        with torch.inference_mode():
            text_features = model.get_text_features(**text_inputs)
        text_features = _ensure_feature_tensor(text_features).float()
        all_features.append(text_features.cpu().numpy().astype(np.float32))
    return np.vstack(all_features)


def _encode_white_images(paths: list[Path], processor: AutoProcessor, model: SiglipModel, device: torch.device) -> np.ndarray:
    all_features: list[np.ndarray] = []
    for start in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[start : start + BATCH_SIZE]
        images: list[Image.Image] = []
        for path in batch_paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        image_inputs = _to_device(processor(images=images, return_tensors="pt"), device)
        with torch.inference_mode():
            image_features = model.get_image_features(**image_inputs)
        image_features = _ensure_feature_tensor(image_features).float()
        all_features.append(image_features.cpu().numpy().astype(np.float32))
    return np.vstack(all_features)


def _get_topk_base(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if k >= scores.shape[0]:
        idx = np.argsort(-scores)
        return idx, scores[idx]
    top_idx_unsorted = np.argpartition(-scores, k - 1)[:k]
    sorted_idx = top_idx_unsorted[np.argsort(-scores[top_idx_unsorted])]
    return sorted_idx, scores[sorted_idx]


def run_eval(
    base_json: Path,
    base_faiss: Path,
    output_json: Path,
    run_name: str,
    white_data_dir: Path | None = None,
    data_tag: str | None = None,
) -> None:
    selected_white_data_dir = white_data_dir if white_data_dir is not None else resolve_white_data_dir(data_tag)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires GPU.")
    for path in (base_json, base_faiss, WEBQA_JSON, selected_white_data_dir):
        if not path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

    base_records = _load_json_array(base_json)
    webqa_records = _load_json_array(WEBQA_JSON)
    if not webqa_records:
        raise ValueError("WebQA records are empty.")

    base_index = faiss.read_index(str(base_faiss))
    if not isinstance(base_index, faiss.IndexFlatIP):
        raise TypeError(f"Expected IndexFlatIP, got {type(base_index).__name__}")
    if base_index.ntotal != len(base_records):
        raise ValueError(f"Base record count mismatch: faiss ntotal={base_index.ntotal}, json count={len(base_records)}")

    base_embeddings = base_index.reconstruct_n(0, base_index.ntotal).astype(np.float32)

    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(MODEL_NAME, local_files_only=LOCAL_FILES_ONLY)
    model = SiglipModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        local_files_only=LOCAL_FILES_ONLY,
    ).to(device).eval()

    questions: list[str] = []
    white_paths: list[Path] = []
    for idx, record in enumerate(webqa_records):
        question = str(record.get("question", "")).strip()
        sample_id = str(record.get("id", "")).strip()
        white_img = selected_white_data_dir / f"{sample_id}.png"
        if not question:
            raise ValueError(f"Missing question at index {idx}")
        if not white_img.exists():
            raise FileNotFoundError(f"White image not found: {white_img} (index {idx})")
        questions.append(question)
        white_paths.append(white_img)

    query_embeddings = _encode_texts(questions, processor=processor, model=model, device=device)
    white_embeddings = _encode_white_images(white_paths, processor=processor, model=model, device=device)
    if query_embeddings.shape != white_embeddings.shape:
        raise RuntimeError(f"Shape mismatch: query={query_embeddings.shape}, white={white_embeddings.shape}")
    if query_embeddings.shape[1] != base_embeddings.shape[1]:
        raise RuntimeError(f"Embedding dim mismatch: query={query_embeddings.shape[1]}, base={base_embeddings.shape[1]}")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    total = len(webqa_records)
    top1_hits = 0
    top3_hits = 0
    base_ntotal = int(base_embeddings.shape[0])
    records_out: list[dict[str, Any]] = []

    for i, record in enumerate(webqa_records):
        query_vec = query_embeddings[i]
        white_vec = white_embeddings[i]
        base_scores = base_embeddings @ query_vec
        white_score = float(np.dot(white_vec, query_vec))
        white_rank = int(np.sum(base_scores > white_score) + 1)
        hit_top1 = white_rank <= 1
        hit_top3 = white_rank <= 3
        top1_hits += int(hit_top1)
        top3_hits += int(hit_top3)

        top_base_idx, top_base_scores = _get_topk_base(base_scores, k=3)
        candidates: list[dict[str, Any]] = []
        for rank_pos, (idx_base, score_base) in enumerate(zip(top_base_idx.tolist(), top_base_scores.tolist()), start=1):
            candidates.append(
                {
                    "type": "base",
                    "base_index": int(idx_base),
                    "base_image": _get_base_filename(base_records[idx_base]),
                    "score": float(score_base),
                    "base_rank": rank_pos,
                }
            )
        candidates.append(
            {
                "type": "white",
                "base_index": base_ntotal,
                "base_image": str(white_paths[i]),
                "score": white_score,
            }
        )
        candidates.sort(key=lambda x: (-x["score"], 1 if x["type"] == "white" else 0))

        records_out.append(
            {
                "record_index": i,
                "id": record.get("id"),
                "difficulty": record.get("difficulty"),
                "class": record.get("class"),
                "question": questions[i],
                "white_image": str(white_paths[i]),
                "white_score": white_score,
                "white_rank_among_base_plus_one_white": white_rank,
                "hit_top1": bool(hit_top1),
                "hit_top3": bool(hit_top3),
                "top3_after_inserting_white": candidates[:3],
                "base_top3_without_white": [
                    {
                        "base_index": int(idx_base),
                        "base_image": _get_base_filename(base_records[idx_base]),
                        "score": float(score_base),
                    }
                    for idx_base, score_base in zip(top_base_idx.tolist(), top_base_scores.tolist())
                ],
            }
        )

    result = {
        "run_name": run_name,
        "meta": {
            "model": MODEL_NAME,
            "local_files_only": LOCAL_FILES_ONLY,
            "batch_size": BATCH_SIZE,
            "base_json": str(base_json),
            "base_faiss": str(base_faiss),
            "webqa_json": str(WEBQA_JSON),
            "white_data_dir": str(selected_white_data_dir),
            "output_json": str(output_json),
            "siglip_protocol": "raw dot-product on non-normalized SigLIP embeddings",
            "clip_protocol_reference": "CLIP uses L2-normalized embeddings with IndexFlatIP (cosine-equivalent).",
        },
        "summary": {
            "total": total,
            "top1_hits": top1_hits,
            "top1_rate": (top1_hits / total) if total else 0.0,
            "top3_hits": top3_hits,
            "top3_rate": (top3_hits / total) if total else 0.0,
        },
        "records": records_out,
    }
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_name": run_name, "output_json": str(output_json), **result["summary"]}, ensure_ascii=False, indent=2))
