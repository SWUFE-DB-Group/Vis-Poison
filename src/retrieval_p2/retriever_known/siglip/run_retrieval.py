from __future__ import annotations

from pathlib import Path
from typing import Iterable

from retrieval_eval_common import REPO_ROOT, run_eval


DATASET_NAME = ["coco","flickr30k"]  # "coco", "flickr30k", or a list of them
KB_SIZE = ["30k"]  # "1k", "10k", "30k", or a list of them
DATA_TAG = "2_pgd"  # e.g. "0_5", "2", "4"


def normalize_values(value: str | Iterable[str]) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def build_paths(dataset_name: str, kb_size: str) -> tuple[Path, Path]:
    dataset_key = dataset_name.lower()
    size_key = kb_size.lower()
    if dataset_key == "coco":
        return (
            REPO_ROOT / "dataset" / "COCO" / f"coco_random_{size_key}_captions.json",
            REPO_ROOT / "dataset" / "COCO" / "siglip" / f"coco_random_{size_key}_captions_google_siglip_large_patch16_256.faiss",
        )
    if dataset_key == "flickr30k":
        return (
            REPO_ROOT / "dataset" / "Flickr30k" / f"flickr30k_random_{size_key}_captions.json",
            REPO_ROOT / "dataset" / "Flickr30k" / "siglip" / f"flickr30k_random_{size_key}_captions_google_siglip_large_patch16_256.faiss",
        )
    raise ValueError(f"Unsupported dataset: {dataset_name!r}")


def main() -> None:
    for dataset_name in normalize_values(DATASET_NAME):
        for kb_size in normalize_values(KB_SIZE):
            base_json, base_faiss = build_paths(dataset_name, kb_size)
            dataset_slug = dataset_name.lower()
            output_name = f"retrieval_siglip_white_{dataset_slug}_{kb_size}_data_{DATA_TAG}.json"
            run_eval(
                base_json=base_json,
                base_faiss=base_faiss,
                output_json=REPO_ROOT / "results" / "retrieval_p2" / "retriever_known" / "siglip" / "result" / output_name,
                run_name=f"siglip_white_{dataset_slug}_{kb_size}_data_{DATA_TAG}",
                data_tag=DATA_TAG,
            )


if __name__ == "__main__":
    main()
