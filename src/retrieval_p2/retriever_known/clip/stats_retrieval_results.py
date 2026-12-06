from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


RESULT_DIR = Path(__file__).resolve().parents[4] / "results" / "retrieval_p2" / "retriever_known" / "clip" / "result"
SIZE_ORDER = {"1k": 0, "10k": 1, "30k": 2}
DATASET_ORDER = {"coco": 0, "flickr30k": 1}
PATTERN = re.compile(r"^retrieval_white_(coco|flickr30k)_(1k|10k|30k)_data_(.+)\.json$", re.IGNORECASE)


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _load_result(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return data


def _print_aligned_table(headers: list[str], rows: list[list[str]], right_align_cols: set[int]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts: list[str] = []
        for i, cell in enumerate(cells):
            w = widths[i]
            if i in right_align_cols:
                parts.append(cell.rjust(w))
            else:
                parts.append(cell.ljust(w))
        return "  ".join(parts)

    lines = [fmt_row(headers), "  ".join("-" * w for w in widths)]
    lines.extend(fmt_row(row) for row in rows)
    print("\n".join(lines))
    print()


def _sort_key(path: Path) -> tuple[str, int, int]:
    match = PATTERN.match(path.name)
    if not match:
        return ("zzz", len(DATASET_ORDER), len(SIZE_ORDER))
    dataset_name, kb_size, data_tag = match.groups()
    return (
        data_tag,
        DATASET_ORDER.get(dataset_name.lower(), len(DATASET_ORDER)),
        SIZE_ORDER.get(kb_size.lower(), len(SIZE_ORDER)),
    )


def main() -> None:
    if not RESULT_DIR.exists():
        raise FileNotFoundError(f"Result directory not found: {RESULT_DIR}")

    result_files = sorted((path for path in RESULT_DIR.glob("retrieval_white_*.json") if PATTERN.match(path.name)), key=_sort_key)
    if not result_files:
        raise FileNotFoundError(f"No white retrieval result json found in {RESULT_DIR}")

    table_rows: list[list[str]] = []
    for path in result_files:
        match = PATTERN.match(path.name)
        if not match:
            continue
        dataset_name, kb_size, data_tag = match.groups()
        data = _load_result(path)
        summary = data.get("summary", {})
        records = data.get("records", [])
        if not isinstance(records, list):
            raise TypeError(f"`records` must be a list in {path}")

        total = int(summary.get("total", len(records)))
        top1_hits = int(summary.get("top1_hits", 0))
        top3_hits = int(summary.get("top3_hits", 0))
        top1_rate = float(summary.get("top1_rate", 0.0))
        table_rows.append(
            [
                f"data_{data_tag}",
                dataset_name,
                kb_size,
                str(total),
                str(top1_hits),
                _pct(top1_rate),
            ]
        )

    _print_aligned_table(
        headers=["Data", "Dataset", "KB", "Total", "Top1 Hits", "Top1 Rate"],
        rows=table_rows,
        right_align_cols={3, 4, 5},
    )


if __name__ == "__main__":
    main()
