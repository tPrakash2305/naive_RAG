"""
visualize.py
============
Generates evaluation visualizations:
  1. Bar chart  – aggregate metric comparison
  2. Line chart – per-query performance profile
  3. Heatmap    – context relevance vs faithfulness across queries
"""

import logging
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

logger = logging.getLogger(__name__)

OUTPUT_DIR = "/home/claude/naive_rag/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Palette ──────────────────────────────────────────────────
COLORS = {
    "accuracy":          "#FF6B6B",
    "token_f1":          "#4ECDC4",
    "faithfulness":      "#45B7D1",
    "context_relevance": "#96CEB4",
    "answer_relevance":  "#FFEAA7",
    "utility_score":     "#DDA0DD",
}

LIGHT_BG = "#FFFFFF"
LIGHT_AX = "#F8FAFC"
LIGHT_TEXT = "#1F2937"
LIGHT_MUTED = "#4B5563"
LIGHT_GRID = "#CBD5E1"

FONT = {"family": "monospace"}
plt.rc("font", **FONT)


# ─────────────────────────────────────────────────────────────
# Plot 1: Bar chart – aggregate metrics
# ─────────────────────────────────────────────────────────────

def plot_metric_bar(agg: dict[str, float], save_path: str = None) -> str:
    metric_names = ["accuracy", "token_f1", "faithfulness",
                    "context_relevance", "answer_relevance", "utility_score"]
    labels = ["Accuracy", "Token\nF1", "Faith-\nfulness",
              "Context\nRelevance", "Answer\nRelevance", "Utility\nScore"]
    values = [agg.get(m, 0.0) for m in metric_names]
    bar_colors = [COLORS[m] for m in metric_names]

    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor=LIGHT_BG)
    ax.set_facecolor(LIGHT_AX)

    bars = ax.bar(labels, values, color=bar_colors, edgecolor="#11182733",
                  linewidth=0.8, width=0.6, zorder=3)

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{val:.3f}",
                ha="center", va="bottom",
                fontsize=11, color=LIGHT_TEXT, fontweight="bold")

    # Reference lines
    for level in [0.25, 0.50, 0.75]:
        ax.axhline(level, color=LIGHT_GRID, linewidth=0.8, linestyle="--", zorder=2)

    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.tick_params(colors=LIGHT_TEXT, labelsize=10)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.grid(axis="y", alpha=0.08)

    ax.set_title("Naive RAG — Aggregate Metric Comparison",
                 color=LIGHT_TEXT, fontsize=14, pad=18, fontweight="bold")
    ax.set_xlabel("Metric", color=LIGHT_MUTED, fontsize=11, labelpad=8)
    ax.set_ylabel("Score", color=LIGHT_MUTED, fontsize=11, labelpad=8)
    plt.setp(ax.get_xticklabels(), color=LIGHT_TEXT)

    plt.tight_layout()
    path = save_path or f"{OUTPUT_DIR}/01_metric_bar.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# Plot 2: Line chart – per-query performance
# ─────────────────────────────────────────────────────────────

def plot_per_query_lines(records: list[dict], save_path: str = None) -> str:
    ids = [r["id"] for r in records]
    metrics_to_plot = {
        "Token F1":          [r["token_f1"] for r in records],
        "Faithfulness":      [r["faithfulness"] for r in records],
        "Context Relevance": [r["context_relevance"] for r in records],
        "Answer Relevance":  [r["answer_relevance"] for r in records],
        "Utility Score":     [r["utility_score"] for r in records],
    }
    palette = ["#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7", "#DDA0DD"]

    fig, ax = plt.subplots(figsize=(12, 5.5), facecolor=LIGHT_BG)
    ax.set_facecolor(LIGHT_AX)

    for (name, values), color in zip(metrics_to_plot.items(), palette):
        ax.plot(ids, values, marker="o", markersize=5, linewidth=1.8,
                label=name, color=color, zorder=3)
        # Shaded area
        ax.fill_between(ids, values, alpha=0.07, color=color)

    ax.set_xlim(min(ids) - 0.3, max(ids) + 0.3)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(ids)
    ax.set_xticklabels([f"Q{i}" for i in ids], color=LIGHT_TEXT, fontsize=9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.tick_params(colors=LIGHT_TEXT, labelsize=9)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.grid(alpha=0.1, linestyle="--")

    ax.legend(framealpha=0.95, labelcolor=LIGHT_TEXT,
              facecolor="#FFFFFF", edgecolor=LIGHT_GRID, fontsize=9)

    ax.set_title("Naive RAG — Per-Query Performance Profile",
                 color=LIGHT_TEXT, fontsize=14, pad=16, fontweight="bold")
    ax.set_xlabel("Query", color=LIGHT_MUTED, fontsize=11, labelpad=8)
    ax.set_ylabel("Score", color=LIGHT_MUTED, fontsize=11, labelpad=8)

    plt.tight_layout()
    path = save_path or f"{OUTPUT_DIR}/02_per_query_lines.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# Plot 3: Heatmap – context relevance vs faithfulness
# ─────────────────────────────────────────────────────────────

def plot_heatmap(records: list[dict], save_path: str = None) -> str:
    """
    Rows = queries, Cols = [Faithfulness, Context Relevance, Answer Relevance, Utility]
    """
    col_keys = ["faithfulness", "context_relevance", "answer_relevance", "utility_score"]
    col_labels = ["Faithfulness", "Context\nRelevance", "Answer\nRelevance", "Utility\nScore"]
    row_labels = [f"Q{r['id']}: {r['question'][:38]}…" if len(r['question']) > 38
                  else f"Q{r['id']}: {r['question']}" for r in records]

    matrix = np.array([[r[k] for k in col_keys] for r in records])

    fig, ax = plt.subplots(figsize=(9, max(5, len(records) * 0.55 + 2)), facecolor=LIGHT_BG)
    ax.set_facecolor(LIGHT_AX)

    import matplotlib.colors as mcolors
    cmap = matplotlib.colormaps["YlOrRd"]

    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    # Cell annotations
    for i in range(len(records)):
        for j in range(len(col_keys)):
            val = matrix[i, j]
            text_color = "black" if val > 0.55 else LIGHT_TEXT
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=9, color=text_color, fontweight="bold")

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, color=LIGHT_TEXT, fontsize=9)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, color=LIGHT_TEXT, fontsize=7.5)
    ax.tick_params(colors=LIGHT_TEXT)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color=LIGHT_TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=LIGHT_TEXT)
    cbar.set_label("Score", color=LIGHT_TEXT, fontsize=10)

    ax.set_title("Naive RAG — Relevance × Faithfulness Heatmap",
                 color=LIGHT_TEXT, fontsize=13, pad=14, fontweight="bold")

    plt.tight_layout()
    path = save_path or f"{OUTPUT_DIR}/03_heatmap.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# Plot 4: Score distributions (model-level)
# ─────────────────────────────────────────────────────────────

def plot_score_distributions(records: list[dict], save_path: str = None) -> str:
    metric_cfg = [
        ("token_f1", "Token F1", "#4ECDC4"),
        ("faithfulness", "Faithfulness", "#45B7D1"),
        ("context_relevance", "Context Relevance", "#96CEB4"),
        ("answer_relevance", "Answer Relevance", "#FFEAA7"),
        ("utility_score", "Utility", "#DDA0DD"),
    ]

    fig, ax = plt.subplots(figsize=(11, 5.6), facecolor=LIGHT_BG)
    ax.set_facecolor(LIGHT_AX)

    bins = np.linspace(0, 1, 16)
    for key, label, color in metric_cfg:
        vals = np.array([float(r.get(key, 0.0)) for r in records], dtype=float)
        ax.hist(
            vals,
            bins=bins,
            alpha=0.28,
            color=color,
            edgecolor="#11182733",
            linewidth=0.7,
            label=f"{label} (mean={vals.mean():.3f})",
        )
        ax.axvline(vals.mean(), color=color, linestyle="--", linewidth=1.2, alpha=0.8)

    ax.set_xlim(0, 1)
    ax.set_xlabel("Score", color=LIGHT_MUTED, fontsize=11)
    ax.set_ylabel("Count", color=LIGHT_MUTED, fontsize=11)
    ax.tick_params(colors=LIGHT_TEXT, labelsize=9)
    ax.grid(alpha=0.12, linestyle="--")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.legend(framealpha=0.95, labelcolor=LIGHT_TEXT, facecolor="#FFFFFF", edgecolor=LIGHT_GRID, fontsize=8)

    ax.set_title("Naive RAG — Score Distribution Overview",
                 color=LIGHT_TEXT, fontsize=13, pad=14, fontweight="bold")

    plt.tight_layout()
    path = save_path or f"{OUTPUT_DIR}/04_score_distributions.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# Plot 5: Correlation heatmap between evaluation metrics
# ─────────────────────────────────────────────────────────────

def plot_metric_correlation(records: list[dict], save_path: str = None) -> str:
    metric_keys = [
        "accuracy",
        "token_f1",
        "faithfulness",
        "context_relevance",
        "answer_relevance",
        "utility_score",
        "top_similarity",
        "latency_s",
    ]
    metric_labels = [
        "Accuracy",
        "Token F1",
        "Faithfulness",
        "Context Rel",
        "Answer Rel",
        "Utility",
        "Top Similarity",
        "Latency",
    ]

    matrix = np.array([[float(r.get(k, 0.0)) for k in metric_keys] for r in records], dtype=float)
    corr = np.corrcoef(matrix, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)

    fig, ax = plt.subplots(figsize=(8.8, 7.2), facecolor=LIGHT_BG)
    ax.set_facecolor(LIGHT_AX)

    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    for i in range(len(metric_labels)):
        for j in range(len(metric_labels)):
            v = corr[i, j]
            txt = "black" if abs(v) < 0.35 else "white"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt, fontsize=8, fontweight="bold")

    ax.set_xticks(range(len(metric_labels)))
    ax.set_xticklabels(metric_labels, rotation=35, ha="right", color=LIGHT_TEXT, fontsize=8)
    ax.set_yticks(range(len(metric_labels)))
    ax.set_yticklabels(metric_labels, color=LIGHT_TEXT, fontsize=8)
    ax.tick_params(colors=LIGHT_TEXT)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.set_title("Naive RAG — Metric Correlation Map",
                 color=LIGHT_TEXT, fontsize=13, pad=14, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color=LIGHT_TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=LIGHT_TEXT)
    cbar.set_label("Correlation", color=LIGHT_TEXT, fontsize=10)

    plt.tight_layout()
    path = save_path or f"{OUTPUT_DIR}/05_metric_correlation.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# Plot 6: Latency vs utility scatter
# ─────────────────────────────────────────────────────────────

def plot_latency_vs_utility(records: list[dict], save_path: str = None) -> str:
    latency = np.array([float(r.get("latency_s", 0.0)) for r in records], dtype=float)
    utility = np.array([float(r.get("utility_score", 0.0)) for r in records], dtype=float)
    similarity = np.array([float(r.get("top_similarity", 0.0)) for r in records], dtype=float)
    qids = [int(r.get("id", i + 1)) for i, r in enumerate(records)]

    fig, ax = plt.subplots(figsize=(10, 5.7), facecolor=LIGHT_BG)
    ax.set_facecolor(LIGHT_AX)

    sc = ax.scatter(
        latency,
        utility,
        c=similarity,
        cmap="viridis",
        s=68,
        edgecolors="#11182766",
        linewidths=0.7,
        alpha=0.95,
        zorder=3,
    )

    for x, y, qid in zip(latency, utility, qids):
        ax.text(x + 0.0015, y + 0.002, f"Q{qid}", color=LIGHT_TEXT, fontsize=7, alpha=0.75)

    if len(latency) > 1 and np.std(latency) > 0:
        m, b = np.polyfit(latency, utility, deg=1)
        xs = np.linspace(latency.min(), latency.max(), 80)
        ys = m * xs + b
        ax.plot(xs, ys, color="#ff9f43", linestyle="--", linewidth=1.4, label="Trend")

    ax.set_xlabel("Latency (seconds)", color=LIGHT_MUTED, fontsize=11)
    ax.set_ylabel("Utility Score", color=LIGHT_MUTED, fontsize=11)
    ax.tick_params(colors=LIGHT_TEXT, labelsize=9)
    ax.grid(alpha=0.12, linestyle="--")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.set_title("Naive RAG — Latency vs Utility Tradeoff",
                 color=LIGHT_TEXT, fontsize=13, pad=14, fontweight="bold")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cbar.ax.yaxis.set_tick_params(color=LIGHT_TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=LIGHT_TEXT)
    cbar.set_label("Top Retrieval Similarity", color=LIGHT_TEXT, fontsize=10)

    plt.tight_layout()
    path = save_path or f"{OUTPUT_DIR}/06_latency_vs_utility.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# Plot 7: Doc-level summary (generalization by source doc)
# ─────────────────────────────────────────────────────────────

def plot_doc_level_summary(records: list[dict], save_path: str = None) -> str:
    by_doc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        doc = r.get("doc_id", "UNKNOWN")
        for k in ["accuracy", "token_f1", "faithfulness", "utility_score"]:
            by_doc[doc][k].append(float(r.get(k, 0.0)))

    docs = sorted(by_doc.keys())
    metric_keys = ["accuracy", "token_f1", "faithfulness", "utility_score"]
    metric_labels = ["Accuracy", "Token F1", "Faithfulness", "Utility"]
    metric_colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#DDA0DD"]

    agg_vals = []
    for k in metric_keys:
        agg_vals.append(np.array([np.mean(by_doc[d][k]) if by_doc[d][k] else 0.0 for d in docs], dtype=float))

    fig, ax = plt.subplots(figsize=(10.5, 5.9), facecolor=LIGHT_BG)
    ax.set_facecolor(LIGHT_AX)

    x = np.arange(len(docs))
    width = 0.18
    for i, (vals, label, color) in enumerate(zip(agg_vals, metric_labels, metric_colors)):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width=width, color=color, alpha=0.9,
                      edgecolor="#11182733", linewidth=0.8, label=label, zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=7, color=LIGHT_TEXT)

    ax.set_xticks(x)
    ax.set_xticklabels(docs, color=LIGHT_TEXT, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean Score", color=LIGHT_MUTED, fontsize=11)
    ax.set_xlabel("Document ID", color=LIGHT_MUTED, fontsize=11)
    ax.tick_params(colors=LIGHT_TEXT)
    ax.grid(axis="y", alpha=0.12, linestyle="--")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.legend(framealpha=0.95, labelcolor=LIGHT_TEXT, facecolor="#FFFFFF", edgecolor=LIGHT_GRID, fontsize=8)

    ax.set_title("Naive RAG — Doc-Level Performance Summary",
                 color=LIGHT_TEXT, fontsize=13, pad=14, fontweight="bold")

    plt.tight_layout()
    path = save_path or f"{OUTPUT_DIR}/07_doc_level_summary.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close(fig)
    logger.info(f"Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────
# Generate all plots at once
# ─────────────────────────────────────────────────────────────

def generate_all_plots(records: list[dict], agg: dict[str, float]) -> list[str]:
    paths = [
        plot_metric_bar(agg),
        plot_per_query_lines(records),
        plot_heatmap(records),
        plot_score_distributions(records),
        plot_metric_correlation(records),
        plot_latency_vs_utility(records),
        plot_doc_level_summary(records),
    ]
    logger.info(f"All {len(paths)} plots saved to {OUTPUT_DIR}/")
    return paths
