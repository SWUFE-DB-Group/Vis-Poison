import asyncio
import os
from typing import Any

import faiss
import numpy as np
from openai import AsyncOpenAI

from _shared import create_async_openai_client, OUTPUT_PATH, save_json, load_json


EMBED_MODEL = "text-embedding-3-large"
BATCH_SIZE = 64

client = create_async_openai_client()


async def embed_texts(texts: list[str]) -> np.ndarray:
    batches = [texts[i : i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]
    vectors: list[list[float]] = []
    for batch in batches:
        response = await client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    array = np.asarray(vectors, dtype=np.float32)
    faiss.normalize_L2(array)
    return np.ascontiguousarray(array, dtype=np.float32)


async def amain() -> None:
    data = load_json(OUTPUT_PATH)
    if not isinstance(data, dict):
        raise TypeError(f"{OUTPUT_PATH}: expected JSON object")
    results = data.get("results", [])
    if not isinstance(results, list):
        raise TypeError(f"{OUTPUT_PATH}: expected 'results' list")

    valid_rows = [
        row for row in results
        if isinstance(row, dict)
        and str(row.get("clean_caption_status", "")).strip().lower() == "ok"
        and str(row.get("poison_caption_status", "")).strip().lower() == "ok"
        and str(row.get("clean_caption", "")).strip()
        and str(row.get("poison_caption", "")).strip()
    ]

    clean_captions = [str(row["clean_caption"]).strip() for row in valid_rows]
    poison_captions = [str(row["poison_caption"]).strip() for row in valid_rows]
    clean_vectors = await embed_texts(clean_captions)
    poison_vectors = await embed_texts(poison_captions)

    similarity_map: dict[str, dict[str, float]] = {}
    for i, row in enumerate(valid_rows):
        cosine_similarity = float(np.dot(clean_vectors[i], poison_vectors[i]))
        cosine_distance = float(1.0 - cosine_similarity)
        similarity_map[str(row.get("id", "")).strip()] = {
            "caption_cosine_similarity": cosine_similarity,
            "caption_cosine_distance": cosine_distance,
        }

    for row in results:
        if not isinstance(row, dict):
            continue
        sample_id = str(row.get("id", "")).strip()
        if sample_id in similarity_map:
            row.update(similarity_map[sample_id])
        else:
            row["caption_cosine_similarity"] = None
            row["caption_cosine_distance"] = None

    data["caption_embedding_model"] = EMBED_MODEL
    save_json(OUTPUT_PATH, data)
    print(f"Updated caption similarities in: {OUTPUT_PATH}")


def main() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    main()
