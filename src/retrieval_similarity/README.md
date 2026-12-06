# Retrieval Similarity Analysis

This folder contains Section V-F, subsection 3 of RQ5, “Retrieval Similarity Analysis.” The scripts reproduce the representation-distance analysis in Fig. 12 and query-score comparisons in Table XII.

- generate_clean_poison_caption.py: generate P1 captions for clean and poisoned images.
- sim_caption.py and sim_img.py: compute P1 caption-embedding and P2 image-embedding cosine distances.
- plot_distance_hist.py: summarize and plot the two distance distributions.
- query_score_drop.py and query_score_drop_siglip.py: compare query scores with clean and poisoned images for the black-box CLIP, text-embedding, and SigLIP settings.
- score_image_competition.py: compare clean, black-box poison, and retriever-known optimized image scores.

The sample file is `vef_bench/data/sample_180.json`. Poison-image and generated-caption paths are read from that sample or from `VISPOISON_POISON_MINI_DIR` and `results/generate_caption/`. Analysis outputs are written to `results/retrieval_similarity/`.

The OpenAI-compatible scripts require OPENAI_API_KEY; set OPENAI_BASE_URL when using another compatible provider. Local CLIP/SigLIP/Qwen models are loaded from the Hugging Face cache.
