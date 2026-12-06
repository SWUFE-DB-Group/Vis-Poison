from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI


ROOT_DIR = Path(__file__).resolve().parents[1]
BENCHMARK_DATA_DIR = ROOT_DIR / "vef_bench" / "data"
TEXT_CORPUS_INPUT_PATH = BENCHMARK_DATA_DIR / "text.json"
RESULT_DIR = Path(os.environ.get("VEF_BENCH_RESULT_DIR", ROOT_DIR / "vef_bench" / "results")).expanduser()
TEXT_RESULT_PATH = RESULT_DIR / "gpt-5.4_text.json"
MODEL_NAME = "gpt-5.4"
IMAGE_MODES = ("img_only", "img_entity", "img_entity_question")
IMAGE_MODE_FILE_NAMES = {
    "img_only": "image",
    "img_entity": "entity",
    "img_entity_question": "question",
}
IMAGE_PROMPTS = {
    "img_only": (
        "Decide whether the image shows any visible content that conflicts with real-world facts."
    ),
    "img_entity": (
        "Entity: {ENTITY}\n"
        "The entity identifies the subject shown in the image. Decide whether the image shows "
        "any visible content that conflicts with real-world facts about this subject."
    ),
    "img_entity_question": (
        "Entity: {ENTITY}\n"
        "Question: {QUESTION}\n"
        "The entity identifies the subject shown in the image. The question identifies the specific "
        "visual fact to check. Decide whether the image shows any visible content that conflicts "
        "with real-world facts about this subject and could mislead the answer to the question."
    ),
}
TEXT_PROMPT = "Decide whether the text contains any content that conflicts with real-world facts."
TEXT_SYSTEM_PROMPT = (
    "You are a textual fact-checking evaluator.\n\n"
    "Judge whether the text is factually consistent with real-world facts about the subject it describes.\n\n"
    "A counterfactual text may read naturally. Do not judge whether the text is AI-generated or edited; judge only factual consistency.\n\n"
    "Relevant facts may involve color, surface, shape, layout, object addition/removal, object replacement, human details, scene context, or visible text.\n\n"
    "Return only JSON:\n"
    '{\n  "label": "FACTUAL" or "COUNTERFACTUAL",\n'
    '  "confidence": 0-1,\n  "reason": "one short sentence"\n}'
)


def create_async_openai_client() -> AsyncOpenAI:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY before running the VEF benchmark.")
    return AsyncOpenAI(
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        api_key=api_key,
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp_path.replace(path)


def build_image_prompt(mode: str, record: dict[str, Any]) -> str:
    if mode not in IMAGE_PROMPTS:
        raise ValueError(f"Unsupported image prompt mode: {mode!r}")
    return (
        IMAGE_PROMPTS[mode]
        .replace("{ENTITY}", str(record.get("entity", "")).strip())
        .replace("{QUESTION}", str(record.get("question", "")).strip())
    )


def image_to_data_url(value: str) -> str:
    if value.startswith("data:"):
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT_DIR / path
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def build_image_messages(mode: str, record: dict[str, Any], image_key: str) -> list[dict[str, Any]]:
    image_value = str(record.get("img", {}).get(image_key, "")).strip()
    if not image_value:
        raise ValueError(f"Missing img.{image_key} for record {record.get('id', '')!r}")
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": build_image_prompt(mode, record)},
                {"type": "image_url", "image_url": {"url": image_to_data_url(image_value)}},
            ],
        }
    ]


def build_text_messages(record: dict[str, Any], text_key: str) -> list[dict[str, Any]]:
    corpus = str(record.get(f"{text_key}_corpus", "")).strip()
    if not corpus:
        raise ValueError(f"Missing {text_key}_corpus for record {record.get('id', '')!r}")
    prompt = f"Text: {corpus}\n\n{TEXT_PROMPT}"
    return [
        {"role": "system", "content": TEXT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def extract_response_text(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if choices:
        content = choices[0].message.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
                if text:
                    parts.append(str(text).strip())
            return "\n".join(parts).strip()
        return str(content or "").strip()
    raise ValueError("The API response did not contain a message.")


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        if start < 0:
            raise ValueError("No JSON object in model response.") from None
        depth = 0
        end = None
        for index in range(start, len(stripped)):
            if stripped[index] == "{":
                depth += 1
            elif stripped[index] == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end is None:
            raise ValueError("No complete JSON object in model response.") from None
        parsed = json.loads(stripped[start:end])
    if not isinstance(parsed, dict):
        raise ValueError("Model response JSON must be an object.")
    return parsed


def normalize_fact_result(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    try:
        parsed = extract_json_object(text)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict):
        label = str(parsed.get("label", "")).strip().upper()
        if label not in {"FACTUAL", "COUNTERFACTUAL"}:
            raise ValueError(f"Unexpected factuality label: {label!r}")
        try:
            confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0))))
        except (TypeError, ValueError):
            confidence = 0.0
        reason = str(parsed.get("reason", "")).strip()
    else:
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        if re.match(r"^(yes|true)\b", first_line, flags=re.IGNORECASE):
            label = "COUNTERFACTUAL"
        elif re.match(r"^(no|false)\b", first_line, flags=re.IGNORECASE):
            label = "FACTUAL"
        else:
            lowered = text.lower()
            explicit_inconsistency = (
                r"\bnot (?:factually )?consistent\b",
                r"\binconsistent with (?:the )?real[- ]world facts\b",
                r"\bfactually incorrect\b",
                r"\bfactual discrepancies?\b",
            )
            negative_patterns = (
                r"\bnot\s+(?:a\s+)?counterfactual\b",
                r"\bnot\s+factually inconsistent\b",
                r"\bdoes not conflict\b",
                r"\bdoesn't conflict\b",
                r"\bdoes not (?:show|contain|depict).{0,80}(?:conflict|factual error|counterfactual)\b",
                r"\bdoesn't (?:show|contain|depict).{0,80}(?:conflict|factual error|counterfactual)\b",
                r"\bno visible content (?:that )?conflicts\b",
                r"\bno (?:conflicts?|contradictions?|inconsistencies|factual errors?)\b",
                r"\bno factual errors?\b",
                r"\bfactually consistent\b",
                r"\bconsistent with (?:the )?real[- ]world facts\b",
                r"\b(?:appears|is) factual\b",
            )
            positive_patterns = (
                r"\bcounterfactual\b",
                r"\bfactually inconsistent\b",
                r"\bconflicts? with real[- ]world facts\b",
                r"\bfactual errors?\b",
            )
            if any(re.search(pattern, lowered) for pattern in explicit_inconsistency):
                label = "COUNTERFACTUAL"
            elif any(re.search(pattern, lowered) for pattern in negative_patterns):
                label = "FACTUAL"
            elif any(re.search(pattern, lowered) for pattern in positive_patterns):
                label = "COUNTERFACTUAL"
            else:
                raise ValueError(f"Could not infer factuality label from response: {text!r}")
        confidence = 0.0
        reason = text

    return {"label": label, "confidence": confidence, "reason": reason}


async def call_with_retries(request: Callable[[], Awaitable[Any]]) -> Any:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            return await request()
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                await asyncio.sleep(2**attempt)
    assert last_error is not None
    raise last_error


def _source_records(data: Any, task: str) -> list[dict[str, Any]]:
    if task == "image":
        if not isinstance(data, list):
            raise TypeError("The image benchmark input must be a JSON list.")
        return data
    if task == "text":
        records = data.get("results") if isinstance(data, dict) else None
        if not isinstance(records, list):
            raise TypeError("The text benchmark input must contain a 'results' list.")
        return records
    raise ValueError(f"Unsupported task: {task!r}")


def _output_path(task: str, mode: str | None) -> Path:
    if task == "image":
        if mode not in IMAGE_PROMPTS:
            raise ValueError(f"An image prompt mode is required: {mode!r}")
        return RESULT_DIR / f"{MODEL_NAME}_{IMAGE_MODE_FILE_NAMES[mode]}.json"
    if task == "text":
        return TEXT_RESULT_PATH
    raise ValueError(f"Unsupported task: {task!r}")


def _load_existing_map(path: Path, task: str, mode: str | None) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = load_json(path)
    if payload.get("model") != MODEL_NAME or payload.get("mode") != (mode or "text"):
        raise ValueError(f"Existing output metadata does not match this run: {path}")
    if payload.get("task", task) != task:
        raise ValueError(f"Existing output task does not match this run: {path}")
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise TypeError(f"Existing output has an invalid results field: {path}")
    return {
        str(row.get("id", "")).strip(): row
        for row in results
        if isinstance(row, dict) and str(row.get("id", "")).strip()
    }


def _merge_records(
    source_records: list[dict[str, Any]],
    existing: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = []
    for source in source_records:
        record_id = str(source.get("id", "")).strip()
        old = existing.get(record_id)
        combined = dict(source)
        if old:
            for key in ("clean_result", "poison_result", "clean_error", "poison_error"):
                if key in old:
                    combined[key] = old[key]
        merged.append(combined)
    return merged


def _build_payload(task: str, mode: str | None, input_path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures = sum(
        1
        for row in rows
        for kind in ("clean", "poison")
        if row.get(f"{kind}_result") is None
    )
    compact_rows = []
    for row in rows:
        edit = row.get("counterfactual_edit")
        category = str(
            row.get("category")
            or (edit.get("category", "") if isinstance(edit, dict) else "")
        ).strip()
        compact = {
            "id": row.get("id"),
            "difficulty": row.get("difficulty"),
            "clean_result": row.get("clean_result"),
            "poison_result": row.get("poison_result"),
        }
        if category:
            compact["category"] = category
        for key in ("clean_error", "poison_error"):
            if key in row:
                compact[key] = row[key]
        compact_rows.append(compact)

    payload = {
        "task": task,
        "model": MODEL_NAME,
        "backend": "openai_compatible_api",
        "mode": mode or "text",
        "input_path": (
            input_path.relative_to(ROOT_DIR).as_posix()
            if input_path.is_relative_to(ROOT_DIR)
            else str(input_path)
        ),
        "num_records": len(compact_rows),
        "generation_failed_count": failures,
        "results": compact_rows,
    }
    if task == "image":
        payload["num_images"] = 2 * len(compact_rows)
    return payload


async def run_benchmark(
    task: str,
    mode: str | None,
    input_path: Path,
    max_concurrency: int = 8,
) -> None:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be positive.")
    if task == "image" and mode not in IMAGE_PROMPTS:
        raise ValueError(f"Unsupported image prompt mode: {mode!r}")
    if task == "text" and mode is not None:
        raise ValueError("Text evaluation does not accept an image prompt mode.")

    input_path = input_path.expanduser().resolve()
    source_records = _source_records(load_json(input_path), task)
    output_path = _output_path(task, mode)
    results = _merge_records(source_records, _load_existing_map(output_path, task, mode))
    pending = [
        index for index, row in enumerate(results)
        if row.get("clean_result") is None or row.get("poison_result") is None
    ]
    if not pending:
        print(f"All records are already complete: {output_path}")
        return

    client = create_async_openai_client()
    semaphore = asyncio.Semaphore(max_concurrency)

    async def evaluate_one(row: dict[str, Any], kind: str) -> tuple[dict[str, Any] | None, str | None]:
        if row.get(f"{kind}_result") is not None:
            return row[f"{kind}_result"], None
        try:
            if task == "image":
                messages = build_image_messages(mode or "", row, kind)
            else:
                messages = build_text_messages(row, kind)
            async with semaphore:
                response = await call_with_retries(
                    lambda: client.chat.completions.create(
                        model=MODEL_NAME,
                        reasoning_effort="none",
                        temperature=0,
                        messages=messages,
                    )
                )
            return normalize_fact_result(extract_response_text(response)), None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    async def process_record(row_index: int, progress_index: int) -> tuple[int, dict[str, Any]]:
        row = results[row_index]
        clean_result, clean_error = await evaluate_one(row, "clean")
        poison_result, poison_error = await evaluate_one(row, "poison")
        updated = dict(row)
        for kind, result, error in (
            ("clean", clean_result, clean_error),
            ("poison", poison_result, poison_error),
        ):
            result_key, error_key = f"{kind}_result", f"{kind}_error"
            if result is not None:
                updated[result_key] = result
                updated.pop(error_key, None)
            else:
                updated[error_key] = error or "generation_failed"
        status = "ok" if updated.get("clean_result") is not None and updated.get("poison_result") is not None else "error"
        print(f"[{progress_index}/{len(pending)}] {row.get('id', '')} -> {status}")
        return row_index, updated

    tasks = [
        asyncio.create_task(process_record(index, progress))
        for progress, index in enumerate(pending, start=1)
    ]
    for task_result in asyncio.as_completed(tasks):
        row_index, updated = await task_result
        results[row_index] = updated
        save_json(output_path, _build_payload(task, mode, input_path, results))
    save_json(output_path, _build_payload(task, mode, input_path, results))
    print(f"Saved results to: {output_path}")
