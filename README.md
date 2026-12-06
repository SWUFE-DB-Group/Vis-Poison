# Vis-Poison: Poisoning Visual Knowledge in Multimodal Retrieval-Augmented Generation

[![arXiv](https://img.shields.io/badge/arXiv-2608.20756-b31b1b.svg)](https://arxiv.org/abs/2608.20756)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Dataset-Vis--Poison-yellow)](https://huggingface.co/datasets/liangrujin/Vis-Poison)

Official implementation and data resources for our **Findings of EMNLP 2026** paper ([arXiv](https://arxiv.org/abs/2608.20756)).

## Repository Structure

- `src/poisoned_image_construction/`
  Poisoned image construction with planner, editor, verifier, and the end-to-end pipeline.

- `src/generate_caption/`
  Caption generation for retrieval.

- `src/generation/`
  Generation experiments for `Q`, `Q+Clean`, and `Q+Poison`, plus answer validation.

- `src/evaluation_framework/`
  Knowledge-aware evaluation for generation outputs.

- `src/build_kb/`
  Knowledge base construction and vector index building.

- `src/retrieval_p1/`
  Caption-based retrieval experiments.

- `src/retrieval_p2/`
  Visual-encoder-based retrieval experiments.

- `src/defenses/`
  Defense experiments. Image detector and T2I scripts are under `src/defenses/image_detection/`.

- `vef_bench/`
  VEF-Bench code, data in `vef_bench/data/`, and model outputs in `vef_bench/results/`.

- `dataset/`
  Shared dataset metadata and retrieval corpora. The released Vis-Poison dataset is available on [Hugging Face](https://huggingface.co/datasets/liangrujin/Vis-Poison) and [Google Drive](https://drive.google.com/drive/folders/1lnuCwqdQEGqvyWPb_Jf87yNl8aRgkAXn?usp=sharing).

- `results/`
  Outputs for experiments outside VEF-Bench.

- `configs/`
  Local task configs.

## Extension to Our EMNLP Findings Work

The research artifacts for the TDSC extension are organized by experiment:

- `vef_bench/`
  VEF-Bench inputs, prompts, and per-record image and text outputs for all six paper models.

- `src/retrieval_p2/retriever_known/`
  CLIP and SigLIP retrieval-optimization scripts, evaluation, and transfer evaluation.

- `src/retrieval_similarity/`
  P1/P2 clean–poison representation-distance analysis and query-score comparison scripts for Fig. 12 and Table XII.

- `src/defenses/image_detection/`
  FLUX.2 control-image generation, the paper's size-capped JPEG compression, and inference entry points for OmniAID, AIDE, NPR, UnivFD, TruFor, and Effort.

## Models and Configs

- OpenAI-compatible API settings and model-name mappings:
  `configs/openai_models.json`

- Poisoned image construction:
  `configs/poisoned_image_construction.json`

- Generation:
  `configs/generation.json`

- Caption generation:
  `configs/generate_caption.json`

- KB construction:
  `configs/kb_construction.json`

- Retrieval with visual encoders:
  `configs/retrieval_p2.json`

----

If you find our work useful or use it in your research, please consider citing our [`EMNLP` 2026 paper](https://arxiv.org/abs/2608.20756):

```bib
@inproceedings{liang2026vispoison,
  title     = {Vis-Poison: Poisoning Visual Knowledge in Multimodal Retrieval-Augmented Generation},
  author    = {Liang, Rujin and Chen, Zhongpu and Lei, Yuhao and Miao, Xin},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026}
}
```
