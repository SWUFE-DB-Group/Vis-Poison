import math
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

from _shared import OUTPUT_PATH, PLOT_PATH, PLOT_TEXT_PATH, load_json, save_text


BINS = 20
THRESHOLD = 0.2
COUNT_TICK_STEP = 20


def configure_acm_like_fonts() -> None:
                plt.rcParams.update(
        {
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "font.family": "serif",
            "font.serif": [
                "Linux Libertine O",
                "Libertine",
                "LinLibertine_R",
                "Times New Roman",
                "Times",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def compute_edges(values: list[float], bins: int) -> list[float]:
    v_min = min(values)
    v_max = max(values)
    if math.isclose(v_min, v_max):
        return [v_min, v_max + 1e-6]
    step = (v_max - v_min) / bins
    return [v_min + i * step for i in range(bins + 1)]


def summarize_series(name: str, values: list[float], edges: list[float]) -> str:
    counts = [0] * (len(edges) - 1)
    for value in values:
        if value >= edges[-1]:
            counts[-1] += 1
            continue
        for i in range(len(edges) - 1):
            left = edges[i]
            right = edges[i + 1]
            if left <= value < right:
                counts[i] += 1
                break
    lines = [
        name,
        f"count: {len(values)}",
        f"mean: {mean(values):.6f}",
        f"min: {min(values):.6f}",
        f"max: {max(values):.6f}",
        f"ratio <= 0.2: {sum(1 for value in values if value <= THRESHOLD) / len(values):.1%}",
        "bins:",
    ]
    for i, count in enumerate(counts):
        left = edges[i]
        right = edges[i + 1]
        lines.append(f"  [{left:.6f}, {right:.6f}{']' if i == len(counts) - 1 else ')'}: {count}")
    return "\n".join(lines)


def compute_bin_counts(values: list[float], edges: list[float]) -> np.ndarray:
    counts, _ = np.histogram(values, bins=np.array(edges, dtype=np.float64))
    return counts.astype(np.int32)


def save_mirrored_hist(
    caption_values: list[float],
    image_values: list[float],
    edges: list[float],
    output_path,
) -> None:
    configure_acm_like_fonts()

    caption_counts = compute_bin_counts(caption_values, edges)
    image_counts = compute_bin_counts(image_values, edges)
    centers = np.array([(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)], dtype=np.float64)
    heights = np.array([edges[i + 1] - edges[i] for i in range(len(edges) - 1)], dtype=np.float64)

    fig, ax = plt.subplots(1, 1, figsize=(6.0, 5.0))
    ax.barh(
        centers,
        -image_counts,
        height=heights * 0.92,
        color="#F58518",
        edgecolor="white",
        linewidth=0.8,
        label="P2",
    )
    ax.barh(
        centers,
        caption_counts,
        height=heights * 0.92,
        color="#4C78A8",
        edgecolor="white",
        linewidth=0.8,
        label="P1",
    )

    max_count = int(max(caption_counts.max(initial=0), image_counts.max(initial=0)))
    x_pad = max(1, math.ceil(max_count * 0.08))
    ax.set_xlim(-(max_count + x_pad), max_count + x_pad)
    ax.axvline(0, color="#444444", linewidth=1.0)

    y_span = edges[-1] - edges[0]
    y_pad = max(y_span * 0.02, 1e-6)
    ax.set_ylim(edges[0] - y_pad, edges[-1] + y_pad)

    tick_limit = int(math.ceil(max_count / COUNT_TICK_STEP) * COUNT_TICK_STEP)
    if tick_limit == 0:
        tick_limit = COUNT_TICK_STEP
    ax.set_xlim(-(tick_limit + x_pad), tick_limit + x_pad)
    x_ticks = np.arange(-tick_limit, tick_limit + 1, COUNT_TICK_STEP, dtype=int)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([str(abs(int(tick))) for tick in x_ticks])

    ax.set_xlabel("Count")
    ax.set_ylabel("Cosine distance")
    ax.grid(axis="x", alpha=0.18, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if edges[0] <= THRESHOLD <= edges[-1]:
        caption_ratio = sum(1 for value in caption_values if value <= THRESHOLD) / len(caption_values)
        image_ratio = sum(1 for value in image_values if value <= THRESHOLD) / len(image_values)
        ax.axhline(THRESHOLD, color="#666666", linestyle="--", linewidth=1.0)
        ax.text(
            -(max_count + x_pad) * 0.97,
            THRESHOLD + y_span * 0.008,
            f"{image_ratio:.1%}",
            fontsize=10,
            color="#A85A10",
            ha="left",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.4},
        )
        ax.text(
            (max_count + x_pad) * 0.97,
            THRESHOLD + y_span * 0.008,
            f"{caption_ratio:.1%}",
            fontsize=10,
            color="#2F5D8A",
            ha="right",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.4},
        )

    ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.12, top=0.90)
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = load_json(OUTPUT_PATH)
    if not isinstance(data, dict):
        raise TypeError(f"{OUTPUT_PATH}: expected JSON object")
    results = data.get("results", [])
    if not isinstance(results, list):
        raise TypeError(f"{OUTPUT_PATH}: expected 'results' list")

    caption_distances = [
        float(row["caption_cosine_distance"])
        for row in results
        if isinstance(row, dict) and row.get("caption_cosine_distance") is not None
    ]
    image_distances = [
        float(row["image_cosine_distance"])
        for row in results
        if isinstance(row, dict) and row.get("image_cosine_distance") is not None
    ]
    if not caption_distances or not image_distances:
        raise ValueError("Both caption and image cosine distance values are required before plotting.")

    global_min = min(min(caption_distances), min(image_distances))
    global_max = max(max(caption_distances), max(image_distances))
    shared_edges = compute_edges([global_min, global_max], BINS)

    save_mirrored_hist(
        caption_values=caption_distances,
        image_values=image_distances,
        edges=shared_edges,
        output_path=PLOT_PATH,
    )

    text_report = "\n\n".join(
        [
            summarize_series("Caption Cosine Distance", caption_distances, shared_edges),
            summarize_series("Image Cosine Distance", image_distances, shared_edges),
        ]
    )
    save_text(PLOT_TEXT_PATH, text_report + "\n")
    print(f"Saved mirrored plot to: {PLOT_PATH}")
    print(f"Saved text summary to: {PLOT_TEXT_PATH}")
    print()
    print(text_report)


if __name__ == "__main__":
    main()
