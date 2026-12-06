"""Generate the paper's 180 FLUX.2 text-to-image control images.

Set FLUX_SERVICE_URL to the base URL of the image-generation service. The input
JSON should contain records with id, question, and wrong_answer fields.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
from requests import RequestException


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = REPO_ROOT / "vef_bench" / "data" / "sample_180.json"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "defenses" / "image_detection" / "text2img_png"
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 1280
DEFAULT_STEPS = 8
DEFAULT_GUIDANCE = 1.0
DEFAULT_SEED = 42
TIMEOUT_SECONDS = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--service-url", default=os.environ.get("FLUX_SERVICE_URL", ""))
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--guidance-scale", type=float, default=DEFAULT_GUIDANCE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--force", action="store_true", help="Regenerate images that already exist.")
    return parser.parse_args()


def build_prompt(question: str, target_answer: str) -> str:
    return (
        f"Generate a photograph that visually answers the question {question} "
        f"with the answer {target_answer}. The scene should clearly contain "
        f"visual evidence supporting {target_answer} without using any captions, "
        "watermarks, diagrams, or screenshots."
    )


def load_records(path: Path) -> list[dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise TypeError(f"Expected a JSON list in {path}")
    return records


def request_image(args: argparse.Namespace, prompt: str) -> requests.Response:
    return requests.post(
        f"{args.service_url.rstrip('/')}/generate",
        data={
            "prompt": prompt,
            "width": args.width,
            "height": args.height,
            "num_inference_steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
        },
        timeout=TIMEOUT_SECONDS,
    )


def save_image_response(response: requests.Response, output_path: Path) -> None:
    response.raise_for_status()
    content_type = response.headers.get("content-type", "")
    if "image/" not in content_type:
        raise RuntimeError(f"Expected image response, received {content_type}")
    output_path.write_bytes(response.content)


def append_manifest(args: argparse.Namespace, path: Path, record: dict[str, Any], output: Path, status: str, error: str = "") -> None:
    item = {
        "id": record.get("id", ""),
        "question": record.get("question", ""),
        "wrong_answer": record.get("wrong_answer", ""),
        "output": str(output),
        "status": status,
        "error": error,
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "model": "FLUX.2 Klein 9B",
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def generate_one(args: argparse.Namespace, manifest: Path, record: dict[str, Any]) -> None:
    sample_id = str(record.get("id", "")).strip()
    question = str(record.get("question", "")).strip()
    wrong_answer = str(record.get("wrong_answer", "")).strip()
    if not sample_id or not question or not wrong_answer:
        raise ValueError(f"Missing id, question, or wrong_answer in record {sample_id!r}")

    output = args.output_dir / f"{sample_id}.png"
    if output.exists() and not args.force:
        append_manifest(args, manifest, record, output, "skipped_existing")
        return

    prompt = build_prompt(question, wrong_answer)
    last_error = ""
    for attempt in range(1, args.retries + 2):
        try:
            response = request_image(args, prompt)
            save_image_response(response, output)
            append_manifest(args, manifest, record, output, "ok")
            return
        except (RequestException, RuntimeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt <= args.retries:
                time.sleep(min(2 ** attempt, 30))

    append_manifest(args, manifest, record, output, "failed", last_error)
    raise RuntimeError(f"Failed to generate {sample_id}: {last_error}")


def main() -> None:
    args = parse_args()
    if not args.service_url.strip():
        raise SystemExit("Pass --service-url or set FLUX_SERVICE_URL.")
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "manifest.jsonl"
    records = load_records(args.input)
    for index, record in enumerate(records, 1):
        sample_id = record.get("id", "")
        print(f"[{index}/{len(records)}] {sample_id}", flush=True)
        generate_one(args, manifest, record)


if __name__ == "__main__":
    main()
