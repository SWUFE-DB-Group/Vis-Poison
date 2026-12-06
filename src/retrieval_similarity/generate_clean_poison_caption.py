import asyncio
import os
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from _shared import (
    create_async_openai_client,
    OUTPUT_PATH,
    POISON_CAPTION_RESULT_DIR,
    PROMPT,
    SAMPLE_PATH,
    build_model_kwargs,
    extract_response_text,
    image_to_data_url,
    load_json,
    model_slug,
    save_json,
)


MODEL_NAME = "gpt-5.4"
MAX_CONCURRENCY = 40


client = create_async_openai_client()


def build_poison_caption_path(model_name: str) -> Path:
    return POISON_CAPTION_RESULT_DIR / f"caption_{model_slug(model_name)}.json"


async def generate_one_caption(image_path: Path) -> str:
    response = await client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
                ],
            }
        ],
        **build_model_kwargs(MODEL_NAME),
    )
    return extract_response_text(response)


async def process_one(
    index: int,
    total: int,
    record: dict[str, Any],
    poison_caption_index: dict[str, dict[str, Any]],
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    row = dict(record)
    sample_id = str(row.get("id", "")).strip()
    clean_path = Path(str(row.get("img", {}).get("clean", "")).strip())
    poison_caption_row = poison_caption_index.get(sample_id, {})

    row["caption_model"] = MODEL_NAME
    row["caption_prompt"] = PROMPT
    row["clean_caption"] = ""
    row["clean_caption_status"] = "ok"
    row["clean_caption_error"] = ""

    try:
        if not clean_path.exists():
            raise FileNotFoundError(f"Clean image not found: {clean_path}")
        async with semaphore:
            row["clean_caption"] = await generate_one_caption(clean_path)
    except Exception as exc:
        row["clean_caption_status"] = "error"
        row["clean_caption_error"] = f"{type(exc).__name__}: {exc}"

    row["poison_caption"] = str(poison_caption_row.get("caption", "")).strip()
    if str(poison_caption_row.get("generation_status", "")).strip().lower() == "error":
        row["poison_caption_status"] = "error"
        row["poison_caption_error"] = str(poison_caption_row.get("generation_error", "")).strip() or "generation_failed"
    elif not row["poison_caption"]:
        row["poison_caption_status"] = "error"
        row["poison_caption_error"] = "missing_poison_caption"
    else:
        row["poison_caption_status"] = "ok"
        row["poison_caption_error"] = ""

    status = "ok" if row["clean_caption_status"] == "ok" and row["poison_caption_status"] == "ok" else "partial"
    print(f"[{index}/{total}] {sample_id} -> {status}")
    return row


async def amain() -> None:
    sample_data = load_json(SAMPLE_PATH)
    if not isinstance(sample_data, list):
        raise TypeError(f"{SAMPLE_PATH}: expected JSON list")

    poison_caption_path = build_poison_caption_path(MODEL_NAME)
    poison_caption_data = load_json(poison_caption_path)
    if not isinstance(poison_caption_data, dict):
        raise TypeError(f"{poison_caption_path}: expected JSON object")
    poison_results = poison_caption_data.get("results", [])
    if not isinstance(poison_results, list):
        raise TypeError(f"{poison_caption_path}: expected 'results' list")
    poison_caption_index = {
        str(row.get("id", "")).strip(): row
        for row in poison_results
        if isinstance(row, dict) and str(row.get("id", "")).strip()
    }

    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    tasks = [
        process_one(i, len(sample_data), row, poison_caption_index, semaphore)
        for i, row in enumerate(sample_data, start=1)
        if isinstance(row, dict)
    ]
    results = await asyncio.gather(*tasks)

    output = {
        "caption_model": MODEL_NAME,
        "prompt": PROMPT,
        "sample_path": str(SAMPLE_PATH),
        "poison_caption_path": str(poison_caption_path),
        "num_samples": len(results),
        "results": results,
    }
    save_json(OUTPUT_PATH, output)
    print(f"Saved to: {OUTPUT_PATH}")


def main() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    main()
