# Retrieval P1

Tests whether captions generated from poisoned images retrieve above clean knowledge-base captions using `text-embedding-3-large`.

Inputs are `vef_bench/data/image.json` with captions for the nine caption models, plus the clean COCO/Flickr30k corpora and their text-embedding FAISS indexes. Build the indexes with `src/build_kb/build_text_embedding_faiss.py`; they are stored under each dataset folder.

`run_retrieval.py` evaluates retrieval and `stats_retrieval.py` summarizes the results. One JSON result is produced per caption model under `results/retrieval_p1/`, along with `retrieval_summary.json`.

```text
python src/retrieval_p1/run_retrieval.py [--model MODEL]
python src/retrieval_p1/stats_retrieval.py
```

Exact score ties count as non-hits for the top-1 and top-3 rates.
