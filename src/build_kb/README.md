# KB Construction

Build FAISS indexes for COCO and Flickr30k:

- Image indexes: CLIP (`openai/clip-vit-base-patch16`), SigLIP (`google/siglip-large-patch16-256`), and Qwen3-VL (`Qwen/Qwen3-VL-Embedding-2B`).
- Caption indexes: `text-embedding-3-large`.

The scripts are `build_clip_image_faiss.py`, `build_siglip_image_faiss.py`, `build_qwen_image_faiss.py`, and `build_text_embedding_faiss.py`. Settings are in `configs/kb_construction.json`; the text embedding model tag is mapped in `configs/openai_models.json`.

Inputs are the caption JSON files under `dataset/COCO/` and `dataset/Flickr30k/`, plus the matching images under each dataset's `imgs/` directory. Each run writes a FAISS index and a `_manifest.json` under `dataset/<dataset>/<backend>/`. CLIP, Qwen3-VL, and text embeddings are L2-normalized; SigLIP embeddings are raw. The indexes use inner product (`IndexFlatIP`).

Example:

```text
python src/build_kb/build_text_embedding_faiss.py --dataset COCO --sizes 10k
```
