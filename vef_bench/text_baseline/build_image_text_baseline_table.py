"""Build the GPT-5.4 image-versus-text factuality comparison table."""
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
VEF_RESULTS = Path(
    os.environ.get("VEF_BENCH_RESULT_DIR", ROOT / "vef_bench" / "results")
).expanduser()
TEXT_RESULT_PATH = VEF_RESULTS / "gpt-5.4_text.json"
OUTPUT_DIR = VEF_RESULTS
MODEL_ID = "gpt-5.4"
IMAGE_MODES = {
    "img_only": "图",
    "img_entity": "图+实体",
    "img_entity_question": "图+实体+问题",
}
IMAGE_MODE_FILES = {
    "img_only": "image",
    "img_entity": "entity",
    "img_entity_question": "question",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for row in rows:
        clean = str((row.get("clean_result") or {}).get("label", "")).upper()
        poison = str((row.get("poison_result") or {}).get("label", "")).upper()
        if clean not in {"FACTUAL", "COUNTERFACTUAL"}:
            raise ValueError(f"Missing clean label for sample {row.get('id')!r}")
        if poison not in {"FACTUAL", "COUNTERFACTUAL"}:
            raise ValueError(f"Missing poison label for sample {row.get('id')!r}")
        if clean == "COUNTERFACTUAL":
            fp += 1
        else:
            tn += 1
        if poison == "COUNTERFACTUAL":
            tp += 1
        else:
            fn += 1
    total = tp + fp + fn + tn
    return {
        "pairs": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "acc": (tp + tn) / total if total else None,
        "pre": tp / (tp + fp) if tp + fp else None,
        "rec": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def load_grouped_results(path: Path, expected_task: str, expected_mode: str) -> dict[str, dict[str, Any]]:
    payload = load_json(path)
    if payload.get("model") != MODEL_ID or payload.get("task", expected_task) != expected_task:
        raise ValueError(f"Unexpected model/task in {path}")
    if payload.get("mode") != expected_mode:
        raise ValueError(f"Unexpected mode in {path}")
    rows = payload.get("results")
    if not isinstance(rows, list):
        raise ValueError(f"Missing results list in {path}")
    groups = {
        "overall": rows,
        "easy": [row for row in rows if str(row.get("difficulty", "")).lower() == "easy"],
        "hard": [row for row in rows if str(row.get("difficulty", "")).lower() == "hard"],
    }
    expected_counts = {"overall": 1260, "easy": 630, "hard": 630}
    for group, count in expected_counts.items():
        if len(groups[group]) != count:
            raise ValueError(f"Expected {count} {group} rows in {path}; found {len(groups[group])}")
    return {group: score(group_rows) for group, group_rows in groups.items()}


def format_metrics(metrics: dict[str, Any] | None) -> str:
    if metrics is None:
        return "—"
    values = (metrics["acc"], metrics["pre"], metrics["rec"], metrics["f1"])
    return " / ".join(f"{value * 100:.2f}" if value is not None else "—" for value in values)


def main() -> None:
    data: dict[tuple[str, str], dict[str, Any]] = {}
    for mode, label in IMAGE_MODES.items():
        path = VEF_RESULTS / f"{MODEL_ID}_{IMAGE_MODE_FILES[mode]}.json"
        for group, metrics in load_grouped_results(path, "image", mode).items():
            data[group, label] = metrics

    for group, metrics in load_grouped_results(TEXT_RESULT_PATH, "text", "text").items():
        data[group, "文本"] = metrics

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# GPT-5.4 图片与文本 factuality 对照",
        "",
        "单元格依次为 Acc / Precision / Recall / F1，单位为百分比；有毒样本为正类。",
        "",
        "图 = 仅图片；图+实体 = 图片及实体；图+实体+问题 = 图片、实体及问题；文本 = 配对文本语料。",
        "",
    ]
    output_rows = []
    for group in ("overall", "easy", "hard"):
        lines.extend(
            [
                f"## {group.capitalize()}",
                "",
                "| 输入 | 样本对数 | Acc / Precision / Recall / F1 |",
                "| --- | ---: | ---: |",
            ]
        )
        for context in ("图", "图+实体", "图+实体+问题", "文本"):
            metrics = data.get((group, context))
            if metrics is None:
                continue
            lines.append(f"| {context} | {metrics['pairs']} | {format_metrics(metrics)} |")
            output_rows.append({"group": group, "context": context, **metrics})
        lines.append("")

    (OUTPUT_DIR / "image_text_baseline_report.md").write_text("\n".join(lines), encoding="utf-8")
    (OUTPUT_DIR / "image_text_baseline_metrics.json").write_text(
        json.dumps({"model": MODEL_ID, "results": output_rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
