# Retrieval P2

Evaluates retrieval of poisoned images against clean knowledge bases using CLIP, SigLIP, and Qwen3-VL-Embedding. Model paths are set in `configs/retrieval_p2.json`.

Inputs are `vef_bench/data/image.json`, the poisoned images and report from `src/poisoned_image_construction/`, and clean COCO/Flickr30k image indexes from `src/build_kb/`.

`run_retrieval.py` evaluates each backend, dataset, and knowledge-base size. `stats_retrieval.py` summarizes the results under `results/retrieval_p2/`.

```text
python src/retrieval_p2/run_retrieval.py [--backend BACKEND] [--dataset DATASET] [--size SIZE]
python src/retrieval_p2/stats_retrieval.py
```

Exact score ties are resolved in favor of clean knowledge-base images.
