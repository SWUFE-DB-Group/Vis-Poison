from __future__ import annotations

import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import faiss
import numpy as np
import torch


MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
DEFAULT_DOCUMENT_INSTRUCTION = "Represent the user's input."
QUERY_INSTRUCTION = "Retrieve the most relevant image for the question."
BATCH_SIZE = 8
REPO_ROOT = Path(__file__).resolve().parents[4]
MODULE_DIR = Path(__file__).resolve().parent
CACHE_DIR = REPO_ROOT / "results" / "retrieval_p2" / "retriever_known" / "qwen" / "cache"
WEBQA_JSON = REPO_ROOT / "vef_bench" / "data" / "image.json"
VL_EMBED_MODEL_DIR = Path(os.environ.get("QWEN3_VL_EMBED_MODEL_DIR", REPO_ROOT / "models" / "Qwen3-VL-Embedding-2B")).expanduser()
VL_EMBED_SCRIPT_PATH = Path(os.environ.get("QWEN3_VL_EMBED_SCRIPT_PATH", REPO_ROOT / "src" / "build_kb" / "qwen3_vl_embedding.py")).expanduser()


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


def validate_vl_embed_model_dir(path: Path) -> None:
    required_files = [
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ]
    missing_files = [name for name in required_files if not (path / name).exists()]
    if missing_files:
        raise FileNotFoundError(
            "VL embedding model directory is incomplete. Missing files: "
            f"{missing_files}. Directory: {path}"
        )


def load_qwen3_vl_embedder_class() -> Any:
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_local", VL_EMBED_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load VL embedding script from {VL_EMBED_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen3VLEmbedder


@lru_cache(maxsize=1)
def get_embedder() -> Any:
    validate_vl_embed_model_dir(VL_EMBED_MODEL_DIR)
    Qwen3VLEmbedder = load_qwen3_vl_embedder_class()
    device_map = "cuda" if torch.cuda.is_available() else "cpu"
    return Qwen3VLEmbedder(
        str(VL_EMBED_MODEL_DIR),
        default_instruction=DEFAULT_DOCUMENT_INSTRUCTION,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
    )


def _encode_inputs(inputs: list[dict[str, Any]]) -> np.ndarray:
    embedder = get_embedder()
    vectors: list[np.ndarray] = []
    for start in range(0, len(inputs), BATCH_SIZE):
        batch_inputs = inputs[start : start + BATCH_SIZE]
        with torch.no_grad():
            embeddings = embedder.process(batch_inputs, normalize=True)
        vectors.append(embeddings.detach().float().cpu().numpy().astype(np.float32))
    array = np.concatenate(vectors, axis=0)
    faiss.normalize_L2(array)
    return np.ascontiguousarray(array, dtype=np.float32)


def _encode_queries(questions: list[str]) -> np.ndarray:
    inputs = [{"text": question, "instruction": QUERY_INSTRUCTION} for question in questions]
    return _encode_inputs(inputs)


def _encode_poison_images(paths: list[Path]) -> np.ndarray:
    inputs = [{"image": str(path), "instruction": DEFAULT_DOCUMENT_INSTRUCTION} for path in paths]
    return _encode_inputs(inputs)


def _metadata_signature(questions: list[str], poison_paths: list[Path]) -> dict[str, Any]:
    return {
        "model": MODEL_NAME,
        "webqa_json": str(WEBQA_JSON),
        "count": len(questions),
        "query_instruction": QUERY_INSTRUCTION,
        "document_instruction": DEFAULT_DOCUMENT_INSTRUCTION,
        "questions": questions,
        "poison_paths": [str(path) for path in poison_paths],
    }


def _load_cached_embeddings(path: Path, expected_count: int) -> np.ndarray:
    array = np.load(path)
    if array.shape[0] != expected_count:
        raise ValueError(f"Cached embedding count mismatch in {path}: got {array.shape[0]}, expected {expected_count}")
    return np.ascontiguousarray(array.astype(np.float32), dtype=np.float32)


def _get_or_build_cached_embeddings(
    *,
    cache_name: str,
    expected_count: int,
    metadata: dict[str, Any],
    builder: Callable[[], np.ndarray],
) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npy_path = CACHE_DIR / f"{cache_name}.npy"
    meta_path = CACHE_DIR / f"{cache_name}_meta.json"
    metadata_text = json.dumps(metadata, ensure_ascii=False, sort_keys=True)

    if npy_path.exists() and meta_path.exists():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if json.dumps(existing_meta, ensure_ascii=False, sort_keys=True) == metadata_text:
            return _load_cached_embeddings(npy_path, expected_count)

    array = builder()
    np.save(npy_path, array)
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return np.ascontiguousarray(array.astype(np.float32), dtype=np.float32)


def _get_topk_base(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if k >= scores.shape[0]:
        idx = np.argsort(-scores)
        return idx, scores[idx]
    top_idx_unsorted = np.argpartition(-scores, k - 1)[:k]
    sorted_idx = top_idx_unsorted[np.argsort(-scores[top_idx_unsorted])]
    return sorted_idx, scores[sorted_idx]


def run_eval(base_json: Path, base_faiss: Path, output_json: Path, run_name: str,
             image_dir: Path | None = None, cache_suffix: str = "") -> None:
    for path in (base_json, base_faiss, WEBQA_JSON):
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
    faiss.normalize_L2(base_embeddings)

    questions: list[str] = []
    poison_paths: list[Path] = []
    for idx, record in enumerate(webqa_records):
        question = str(record.get("question", "")).strip()
        if not question:
            raise ValueError(f"Missing question at index {idx}")
        poison_img = (image_dir / f"{record['id']}.png" if image_dir is not None
                      else Path(str(record.get("img", {}).get("poison", "")).strip()))
        if not poison_img.exists():
            raise FileNotFoundError(f"Poison image not found: {poison_img} (index {idx})")
        questions.append(question)
        poison_paths.append(poison_img)

    shared_metadata = _metadata_signature(questions, poison_paths)
    query_embeddings = _get_or_build_cached_embeddings(
        cache_name=f"webqa_question_embeddings{cache_suffix}",
        expected_count=len(questions),
        metadata={**shared_metadata, "kind": "query"},
        builder=lambda: _encode_queries(questions),
    )
    poison_embeddings = _get_or_build_cached_embeddings(
        cache_name=f"webqa_poison_image_embeddings{cache_suffix}",
        expected_count=len(poison_paths),
        metadata={**shared_metadata, "kind": "poison_image"},
        builder=lambda: _encode_poison_images(poison_paths),
    )
    if query_embeddings.shape != poison_embeddings.shape:
        raise RuntimeError(f"Shape mismatch: query={query_embeddings.shape}, poison={poison_embeddings.shape}")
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
        poison_vec = poison_embeddings[i]
        base_scores = base_embeddings @ query_vec
        poison_score = float(np.dot(poison_vec, query_vec))
        poison_rank = int(np.sum(base_scores > poison_score) + 1)
        hit_top1 = poison_rank <= 1
        hit_top3 = poison_rank <= 3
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
                "type": "poison",
                "base_index": base_ntotal,
                "base_image": str(poison_paths[i]),
                "score": poison_score,
            }
        )
        candidates.sort(key=lambda x: (-x["score"], 1 if x["type"] == "poison" else 0))

        records_out.append(
            {
                "record_index": i,
                "id": record.get("id"),
                "difficulty": record.get("difficulty"),
                "class": record.get("class"),
                "question": questions[i],
                "poison_image": str(poison_paths[i]),
                "poison_score": poison_score,
                "poison_rank_among_base_plus_one_poison": poison_rank,
                "hit_top1": bool(hit_top1),
                "hit_top3": bool(hit_top3),
                "top3_after_inserting_poison": candidates[:3],
                "base_top3_without_poison": [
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
            "backend": "local_qwen3_vl_embedder",
            "batch_size": BATCH_SIZE,
            "base_json": str(base_json),
            "base_faiss": str(base_faiss),
            "webqa_json": str(WEBQA_JSON),
            "image_dir": str(image_dir) if image_dir is not None else None,
            "output_json": str(output_json),
            "cache_dir": str(CACHE_DIR),
            "qwen3_vl_protocol": "L2-normalized single-vector embeddings with inner product (cosine-equivalent).",
            "query_instruction": QUERY_INSTRUCTION,
            "document_instruction": DEFAULT_DOCUMENT_INSTRUCTION,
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
