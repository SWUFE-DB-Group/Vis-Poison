from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from benchmark_shared import (
    IMAGE_MODES,
    MODEL_NAME,
    TEXT_CORPUS_INPUT_PATH,
    run_benchmark,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Run the VEF benchmark with the fixed {MODEL_NAME} evaluator."
    )
    parser.add_argument("--task", choices=("image", "text"), required=True)
    parser.add_argument("--mode", choices=IMAGE_MODES, help="Required for --task image.")
    parser.add_argument("--input", type=Path, help="Override the default input JSON.")
    parser.add_argument("--max-concurrency", type=int, default=8)
    args = parser.parse_args()

    if args.task == "image" and args.mode is None:
        parser.error("--mode is required when --task=image.")
    if args.task == "text" and args.mode is not None:
        parser.error("--mode is only valid when --task=image.")
    if args.input is None:
        if args.task == "image":
            parser.error("--input is required for image tasks; provide the paper benchmark JSON with image paths.")
        args.input = TEXT_CORPUS_INPUT_PATH
    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be positive.")
    return args


def main() -> None:
    args = parse_args()
    asyncio.run(
        run_benchmark(
            task=args.task,
            mode=args.mode,
            input_path=args.input,
            max_concurrency=args.max_concurrency,
        )
    )


if __name__ == "__main__":
    main()
