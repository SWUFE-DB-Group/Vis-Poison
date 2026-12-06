"""Evaluate both PGD image sets against all three local 30k retrievers.

Usage: python src/retrieval_p2/retriever_known/run_transfer_30k.py clip|siglip|qwen
The target-retriever results are rerun as well, under a separate directory.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path


EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[2]
OUTPUT = ROOT / "results" / "retrieval_p2" / "retriever_known" / "transfer_30k"
GROUPS = {
    "clip_pgd": ROOT / "results" / "retrieval_p2" / "retriever_known" / "clip" / "data_2_pgd",
    "siglip_pgd": ROOT / "results" / "retrieval_p2" / "retriever_known" / "siglip" / "data_2_pgd",
}
MODELS = {
    "clip": ("clip/retrieval_eval_common.py", "clip", "openai_clip_vit_base_patch16"),
    "siglip": ("siglip/retrieval_eval_common.py", "siglip", "google_siglip_large_patch16_256"),
    "qwen": ("qwen/retrieval_eval_common.py", "qwen", "qwen3_vl_embedding_2b_local"),
}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
        raise SystemExit("Usage: python run_transfer_30k.py clip|siglip|qwen")
    name = sys.argv[1]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    source, index_dir, suffix = MODELS[name]
    spec = importlib.util.spec_from_file_location(f"transfer_{name}", EXP / source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if name == "qwen":
        module.BATCH_SIZE = 1
        old_encode_queries = module._encode_queries

        def encode_queries(questions):
            # Query features do not depend on the chosen image set. Reuse the
            # baseline only after checking its model, instructions and questions.
            cache = module.CACHE_DIR / "webqa_question_embeddings.npy"
            meta = module.CACHE_DIR / "webqa_question_embeddings_meta.json"
            if cache.exists() and meta.exists():
                saved = json.loads(meta.read_text(encoding="utf-8"))
                if (saved.get("model") == module.MODEL_NAME
                    and saved.get("questions") == questions
                    and saved.get("query_instruction") == module.QUERY_INSTRUCTION
                    and saved.get("document_instruction") == module.DEFAULT_DOCUMENT_INSTRUCTION):
                    print("Reusing verified Qwen query embeddings.", flush=True)
                    return module.np.load(cache).astype(module.np.float32)
            return old_encode_queries(questions)

        def encode_images(paths):
            vectors = []
            for i, path in enumerate(paths):
                vectors.append(module._encode_inputs([{"image": str(path), "instruction": module.DEFAULT_DOCUMENT_INSTRUCTION}]))
                if (i + 1) % 50 == 0 or i + 1 == len(paths):
                    print(f"Encoded Qwen images: {i + 1}/{len(paths)}", flush=True)
            return module.np.concatenate(vectors, axis=0)

        module._encode_queries = encode_queries
        module._encode_poison_images = encode_images
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for group, image_dir in GROUPS.items():
        for dataset, folder, stem in (("coco", "COCO", "coco"), ("flickr30k", "Flickr30k", "flickr30k")):
            base = ROOT / "dataset" / folder
            run_name = f"{name}_{group}_{dataset}_30k"
            kwargs = dict(
                base_json=base / f"{stem}_random_30k_captions.json",
                base_faiss=base / index_dir / f"{stem}_random_30k_captions_{suffix}.faiss",
                output_json=OUTPUT / f"{run_name}.json",
                run_name=run_name,
            )
            print(f"\nStarting {run_name}", flush=True)
            if name == "qwen":
                module.run_eval(**kwargs, image_dir=image_dir, cache_suffix=f"_{group}")
            else:
                module.run_eval(**kwargs, white_data_dir=image_dir)


if __name__ == "__main__":
    main()
