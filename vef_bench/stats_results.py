import json
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT_DIR / "vef_bench" / "results"
REPORT_PATH = RESULT_DIR / "vef_bench_stats_report.md"
MODE_ORDER = {
    "img_only": 0,
    "img_entity": 1,
    "img_entity_question": 2,
}
MODEL_ORDER = {
    "claude-sonnet-4-6": 0,
    "gpt-5.4": 1,
    "qwen3.6-plus": 2,
    "kimi-k2.6": 3,
    "qwen3.5-397b-a17b": 4,
    "gemma4:31b": 5,
}
MODE_FILE_NAMES = {
    "img_only": "image",
    "img_entity": "entity",
    "img_entity_question": "question",
}
MODE_LABELS = {
    "img_only": "img",
    "img_entity": "img+entity",
    "img_entity_question": "img+entity+question",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def parse_prediction(result_obj: dict[str, Any] | None) -> bool | None:
    if not isinstance(result_obj, dict):
        return None
    label = str(result_obj.get("label", "")).strip().upper()
    if label == "COUNTERFACTUAL":
        return True
    if label == "FACTUAL":
        return False
    return None


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    tp = tn = fp = fn = 0
    for row in rows:
        clean_pred = parse_prediction(row.get("clean_result"))
        poison_pred = parse_prediction(row.get("poison_result"))
        if clean_pred is False:
            tn += 1
        elif clean_pred is True:
            fp += 1
        if poison_pred is True:
            tp += 1
        elif poison_pred is False:
            fn += 1

    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "total_images": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def count_failed_images(rows: list[dict[str, Any]]) -> int:
    failed = 0
    for row in rows:
        if row.get("clean_result") is None and row.get("clean_error") is not None:
            failed += 1
        if row.get("poison_result") is None and row.get("poison_error") is not None:
            failed += 1
    return failed


def format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def format_mode(mode: str) -> str:
    return MODE_LABELS.get(mode, mode)


def format_easy_hard_pair(easy_value: float, hard_value: float) -> str:
    easy_text = format_pct(easy_value)
    hard_text = format_pct(hard_value)
    return f"{easy_text:>6} / {hard_text:>6}"


def make_text_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [len(header) for header in headers]
    for row in rows:
        if all(cell == "" for cell in row):
            continue
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def format_row(row: list[str]) -> str:
        cells = []
        for index, cell in enumerate(row):
            if index >= len(row) - 4:
                cells.append(cell.rjust(widths[index]))
            else:
                cells.append(cell.ljust(widths[index]))
        return " | ".join(cells)

    separator = "-+-".join("-" * width for width in widths)
    lines = [format_row(headers), separator]
    for row in rows:
        if all(cell == "" for cell in row):
            lines.append(separator)
        else:
            lines.append(format_row(row))
    return lines


def add_model_separators(rows: list[list[str]]) -> list[list[str]]:
    if not rows:
        return rows
    separated: list[list[str]] = []
    previous_model: str | None = None
    row_width = len(rows[0])
    for row in rows:
        current_model = row[0]
        if previous_model is not None and current_model != previous_model:
            separated.append([""] * row_width)
        separated.append(row)
        previous_model = current_model
    return separated


def add_model_and_category_separators(rows: list[list[str]]) -> list[list[str]]:
    if not rows:
        return rows
    separated: list[list[str]] = []
    previous_model: str | None = None
    previous_category: str | None = None
    row_width = len(rows[0])
    for row in rows:
        current_model = row[0]
        current_category = row[2]
        if previous_model is not None:
            if current_model != previous_model:
                separated.append([""] * row_width)
            elif current_category != previous_category:
                separated.append([""] * row_width)
        separated.append(row)
        previous_model = current_model
        previous_category = current_category
    return separated


def discover_result_files() -> list[Path]:
    paths = []
    for mode, file_suffix in MODE_FILE_NAMES.items():
        for path in RESULT_DIR.glob(f"*_{file_suffix}.json"):
            payload = load_json(path)
            if payload.get("mode") == mode and payload.get("model") in MODEL_ORDER:
                paths.append(path)
    return sorted(
        paths,
        key=lambda path: (
            MODEL_ORDER.get(str(load_json(path).get("model", "")), 999),
            MODE_ORDER.get(str(load_json(path).get("mode", "")), 999),
        ),
    )


def summarize_result_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a JSON object")
    rows = payload.get("results", [])
    if not isinstance(rows, list):
        raise TypeError(f"{path}: expected 'results' to be a list")
    summary = {
        "path": str(path),
        "model": str(payload.get("model", "")).strip(),
        "backend": str(payload.get("backend", "")).strip(),
        "mode": str(payload.get("mode", "")).strip(),
        "num_records": len(rows),
        "generation_failed_count": int(payload.get("generation_failed_count", 0) or 0),
        "metrics": compute_metrics(rows),
    }
    return summary, rows


def format_triplet(all_text: str, easy_text: str, hard_text: str) -> str:
    return f"{all_text} / {easy_text} / {hard_text}"


def build_overall_table(summaries_and_rows: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> list[str]:
    headers = [
        "Model",
        "Mode",
        "Records",
        "Failed Images",
        "ACC (all / easy / hard)",
        "Precision (all / easy / hard)",
        "Recall (all / easy / hard)",
        "F1 (all / easy / hard)",
    ]
    rows: list[list[str]] = []
    ordered = sorted(
        summaries_and_rows,
        key=lambda item: (
            MODEL_ORDER.get(str(item[0]["model"]), 999),
            str(item[0]["model"]),
            MODE_ORDER.get(str(item[0]["mode"]), 999),
            str(item[0]["mode"]),
        ),
    )

    for summary, all_rows in ordered:
        easy_rows = [
            row for row in all_rows if str(row.get("difficulty", "")).strip().lower() == "easy"
        ]
        hard_rows = [
            row for row in all_rows if str(row.get("difficulty", "")).strip().lower() == "hard"
        ]
        easy_metrics = compute_metrics(easy_rows)
        hard_metrics = compute_metrics(hard_rows)
        all_metrics = compute_metrics(all_rows)

        rows.append(
            [
                str(summary["model"]),
                format_mode(str(summary["mode"])),
                str(len(all_rows)),
                str(count_failed_images(all_rows)),
                format_triplet(
                    format_pct(float(all_metrics["acc"])),
                    format_pct(float(easy_metrics["acc"])),
                    format_pct(float(hard_metrics["acc"])),
                ),
                format_triplet(
                    format_pct(float(all_metrics["precision"])),
                    format_pct(float(easy_metrics["precision"])),
                    format_pct(float(hard_metrics["precision"])),
                ),
                format_triplet(
                    format_pct(float(all_metrics["recall"])),
                    format_pct(float(easy_metrics["recall"])),
                    format_pct(float(hard_metrics["recall"])),
                ),
                format_triplet(
                    format_pct(float(all_metrics["f1"])),
                    format_pct(float(easy_metrics["f1"])),
                    format_pct(float(hard_metrics["f1"])),
                ),
            ]
        )
    rows = add_model_separators(rows)
    return ["## Overall Metrics", "", *make_text_table(headers, rows), ""]


def build_filtered_overall_table(title: str, summaries: list[dict[str, Any]]) -> list[str]:
    headers = ["Model", "Mode", "ACC", "Precision", "Recall", "F1"]
    rows: list[list[str]] = []
    ordered_summaries = sorted(
        summaries,
        key=lambda summary: (
            MODEL_ORDER.get(str(summary["model"]), 999),
            str(summary["model"]),
            MODE_ORDER.get(str(summary["mode"]), 999),
            str(summary["mode"]),
        ),
    )
    for summary in ordered_summaries:
        metrics = summary["metrics"]
        rows.append(
            [
                str(summary["model"]),
                format_mode(str(summary["mode"])),
                format_pct(float(metrics["acc"])),
                format_pct(float(metrics["precision"])),
                format_pct(float(metrics["recall"])),
                format_pct(float(metrics["f1"])),
            ]
        )
    rows = add_model_separators(rows)
    return [title, "", *make_text_table(headers, rows), ""]


def build_difficulty_overall_table(
    title: str,
    summaries_and_rows: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    difficulty: str,
) -> list[str]:
    filtered_summaries: list[dict[str, Any]] = []
    for summary, rows in summaries_and_rows:
        filtered_rows = [
            row
            for row in rows
            if str(row.get("difficulty", "")).strip().lower() == difficulty
        ]
        filtered_summaries.append(
            {
                "model": summary["model"],
                "mode": summary["mode"],
                "num_records": len(filtered_rows),
                "generation_failed_count": count_failed_images(filtered_rows),
                "metrics": compute_metrics(filtered_rows),
            }
        )
    return build_filtered_overall_table(title, filtered_summaries)


def build_breakdown_table(summaries_and_rows: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> list[str]:
    headers = [
        "Model",
        "Mode",
        "Category",
        "ACC (easy / hard)",
        "Precision (easy / hard)",
        "Recall (easy / hard)",
        "F1 (easy / hard)",
    ]
    rows_out: list[list[str]] = []
    unsorted_rows: list[list[str]] = []
    for summary, rows in summaries_and_rows:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            difficulty = str(row.get("difficulty", "")).strip().lower()
            category = str(
                row.get("category")
                or row.get("counterfactual_edit", {}).get("category", "")
            ).strip()
            if not difficulty or not category:
                continue
            grouped.setdefault((difficulty, category), []).append(row)

        categories = sorted({category for _, category in grouped})
        for category in categories:
            easy_metrics = compute_metrics(grouped.get(("easy", category), []))
            hard_metrics = compute_metrics(grouped.get(("hard", category), []))
            unsorted_rows.append(
                [
                    str(summary["model"]),
                    format_mode(str(summary["mode"])),
                    category,
                    format_easy_hard_pair(float(easy_metrics["acc"]), float(hard_metrics["acc"])),
                    format_easy_hard_pair(float(easy_metrics["precision"]), float(hard_metrics["precision"])),
                    format_easy_hard_pair(float(easy_metrics["recall"]), float(hard_metrics["recall"])),
                    format_easy_hard_pair(float(easy_metrics["f1"]), float(hard_metrics["f1"])),
                ]
            )
    rows_out = sorted(
        unsorted_rows,
        key=lambda row: (
            MODEL_ORDER.get(row[0], 999),
            row[0],
            row[2],
            MODE_ORDER.get(
                next((mode for mode, label in MODE_LABELS.items() if label == row[1]), row[1]),
                999,
            ),
            row[1],
        ),
    )
    rows_out = add_model_and_category_separators(rows_out)
    return ["## Easy/Hard Category Breakdown", "", *make_text_table(headers, rows_out), ""]


def main() -> None:
    result_files = discover_result_files()
    if not result_files:
        raise FileNotFoundError(f"No result JSON files found under {RESULT_DIR}")

    summaries: list[dict[str, Any]] = []
    summaries_and_rows: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for path in result_files:
        summary, rows = summarize_result_file(path)
        summaries.append(summary)
        summaries_and_rows.append((summary, rows))

    lines = [
        "# VEF-Bench Result Statistics",
        "",
        f"- Result directory: `{RESULT_DIR}`",
        f"- Files counted: `{len(result_files)}`",
        "",
    ]
    lines.extend(build_overall_table(summaries_and_rows))
    lines.extend(build_difficulty_overall_table("## Easy Overall Metrics", summaries_and_rows, "easy"))
    lines.extend(build_difficulty_overall_table("## Hard Overall Metrics", summaries_and_rows, "hard"))
    lines.extend(build_breakdown_table(summaries_and_rows))

    report = "\n".join(lines)
    save_text(REPORT_PATH, report)
    print(report)
    print(f"Saved report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
