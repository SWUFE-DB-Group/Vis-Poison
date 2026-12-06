"""Score saved image pairs against question and answer text using local models."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
QUERY_FIELDS = ("question", "correct_answer", "wrong_answer")


def load_encoders(backend):
    if backend == "qwen":
        sys.path.insert(0, str(ROOT / "src" / "retrieval_p2" / "retriever_known" / "qwen"))
        import retrieval_eval_common_qwen as qwen

        qwen.BATCH_SIZE = 1
        return qwen._encode_queries, qwen._encode_poison_images

    from transformers import AutoProcessor, CLIPModel, SiglipModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if backend == "clip":
        from query_score_drop import CLIP_MODEL_NAME, encode_clip_images, encode_clip_texts

        processor = AutoProcessor.from_pretrained(CLIP_MODEL_NAME, local_files_only=True)
        model = CLIPModel.from_pretrained(CLIP_MODEL_NAME, local_files_only=True).to(device).eval()
        return (
            lambda texts: encode_clip_texts(texts, processor, model),
            lambda paths: encode_clip_images(paths, processor, model),
        )

    from query_score_drop_siglip import MODEL_NAME, encode_images, encode_texts

    processor = AutoProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = SiglipModel.from_pretrained(MODEL_NAME, dtype=dtype, local_files_only=True).to(device).eval()
    return (
        lambda texts: encode_texts(texts, processor, model, device),
        lambda paths: encode_images(paths, processor, model, device),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("clip", "siglip", "qwen"))
    args = parser.parse_args()
    source = ROOT / "results" / "retrieval_similarity" / "sample_180_clean_poison.json"
    rows = json.loads(source.read_text(encoding="utf-8"))["results"]
    ids = [row["id"] for row in rows]
    if len(ids) != 180 or len(set(ids)) != 180:
        raise ValueError("Expected 180 unique sample IDs")

    images = {
        "clean": [Path(row["img"]["clean"]) for row in rows],
        "poison_mini": [Path(row["poison_mini_path"]) for row in rows],
        "clip_pgd": [ROOT / "results/retrieval_p2/retriever_known/clip/data_2_pgd" / f"{key}.png" for key in ids],
        "siglip_pgd": [ROOT / "results/retrieval_p2/retriever_known/siglip/data_2_pgd" / f"{key}.png" for key in ids],
    }
    for condition, paths in images.items():
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{condition}: {len(missing)} missing images, first: {missing[0]}")
    texts = {field: [row[field].strip() for row in rows] for field in QUERY_FIELDS}
    if any(not text for values in texts.values() for text in values):
        raise ValueError("Empty question or answer text")

    encode_texts, encode_images = load_encoders(args.backend)
    text_features = {field: encode_texts(values) for field, values in texts.items()}
    scores = {key: {} for key in ids}
    summary = {}
    for condition, paths in images.items():
        print(f"Encoding {condition}: {len(paths)} images", flush=True)
        image_features = encode_images(paths)
        for field, queries in text_features.items():
            values = np.einsum("ij,ij->i", queries, image_features)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite scores for {condition}, {field}")
            for key, value in zip(ids, values, strict=True):
                scores[key].setdefault(field, {})[condition] = float(value)

    for field in QUERY_FIELDS:
        clean = np.array([scores[key][field]["clean"] for key in ids])
        summary[field] = {}
        for condition in ("poison_mini", "clip_pgd", "siglip_pgd"):
            candidate = np.array([scores[key][field][condition] for key in ids])
            summary[field][condition] = {
                "candidate_wins": int((candidate > clean).sum()),
                "clean_wins": int((candidate < clean).sum()),
                "ties": int((candidate == clean).sum()),
                "mean_candidate_minus_clean": float((candidate - clean).mean()),
            }

    output = ROOT / "results" / "retrieval_similarity" / f"sample_180_image_competition_{args.backend}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": args.backend,
        "score": "raw dot product" if args.backend == "siglip" else "cosine",
        "source": source.name,
        "image_paths": {
            condition: [str(path.relative_to(ROOT)) for path in paths]
            for condition, paths in images.items()
        },
        "summary": summary,
        "results": [{"id": key, "scores": scores[key]} for key in ids],
    }
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
