# Retriever-Known P2

This folder contains retrieval-optimization and transfer-evaluation scripts for the retriever-known setting.

- clip/: CLIP ViT-B/16 image optimization, P2 retrieval evaluation, and statistics.
- siglip/: SigLIP ViT-L/16 image optimization, P2 retrieval evaluation, and statistics.
- qwen/: Qwen3-VL evaluator used as a transfer target.
- run_transfer_30k.py: evaluates CLIP- and SigLIP-optimized images across the P2 targets.

By default, the builders read `vef_bench/data/image.json` and write images under `results/retrieval_p2/retriever_known/`. Set `RETRIEVER_KNOWN_INPUT` when using another sample file; for the paper's 180-pair analysis, point it to `vef_bench/data/sample_180.json`. CLIP/SigLIP checkpoints are loaded from the local Hugging Face cache. The Qwen transfer evaluator uses `QWEN3_VL_EMBED_MODEL_DIR` if the model is not available from its default local configuration.

Example commands:

~~~~bash
python src/retrieval_p2/retriever_known/clip/build_retriever_known_images.py
python src/retrieval_p2/retriever_known/clip/run_retrieval.py
python src/retrieval_p2/retriever_known/clip/stats_retrieval_results.py
python src/retrieval_p2/retriever_known/run_transfer_30k.py clip
~~~~

Run the matching scripts under siglip/ for SigLIP.
