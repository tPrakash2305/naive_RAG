import csv
import json
import os

from evaluation import accuracy_score, utility_score
from visualize import (
    plot_doc_level_summary,
    plot_heatmap,
    plot_latency_vs_utility,
    plot_metric_bar,
    plot_metric_correlation,
    plot_per_query_lines,
    plot_score_distributions,
)

ROOT = os.path.dirname(__file__)
RESULTS_PATH = os.path.join(ROOT, "eval_results.json")
PLOTS_DIR = os.path.join(ROOT, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

records = data["records"]
agg = data["aggregate"]

# Backfill accuracy for existing eval_results generated before accuracy metric was introduced.
for r in records:
    if "accuracy" not in r:
        r["accuracy"] = accuracy_score(r.get("predicted_answer", ""), r.get("ground_truth", ""))
    # Keep utility consistent with current metric definition (uses accuracy, not exact_match).
    r["utility_score"] = utility_score(r)

if "accuracy" not in agg:
    acc_vals = [float(r.get("accuracy", 0.0)) for r in records]
    agg["accuracy"] = round(sum(acc_vals) / len(acc_vals), 4) if acc_vals else 0.0

util_vals = [float(r.get("utility_score", 0.0)) for r in records]
agg["utility_score"] = round(sum(util_vals) / len(util_vals), 4) if util_vals else 0.0

# Create local plot files used by Streamlit dashboard.
plot_metric_bar(agg, save_path=os.path.join(PLOTS_DIR, "01_metric_bar.png"))
plot_per_query_lines(records, save_path=os.path.join(PLOTS_DIR, "02_per_query_lines.png"))
plot_heatmap(records, save_path=os.path.join(PLOTS_DIR, "03_heatmap.png"))
plot_score_distributions(records, save_path=os.path.join(PLOTS_DIR, "04_score_distributions.png"))
plot_metric_correlation(records, save_path=os.path.join(PLOTS_DIR, "05_metric_correlation.png"))
plot_latency_vs_utility(records, save_path=os.path.join(PLOTS_DIR, "06_latency_vs_utility.png"))
plot_doc_level_summary(records, save_path=os.path.join(PLOTS_DIR, "07_doc_level_summary.png"))

# Aggregate metric comparison table (CSV)
agg_keys = [
    "accuracy",
    "token_f1",
    "token_precision",
    "token_recall",
    "faithfulness",
    "context_relevance",
    "answer_relevance",
    "utility_score",
]
agg_csv = os.path.join(ROOT, "naive_rag_aggregate_metrics.csv")
with open(agg_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["metric", "value"])
    for k in agg_keys:
        writer.writerow([k, f"{agg.get(k, 0.0):.4f}"])

# Per-query metric comparison table (CSV)
per_query_csv = os.path.join(ROOT, "naive_rag_per_query_metrics.csv")
per_query_headers = [
    "id",
    "doc_id",
    "question",
    "token_f1",
    "faithfulness",
    "context_relevance",
    "answer_relevance",
    "utility_score",
    "accuracy",
    "latency_s",
    "top_chunk_id",
    "top_similarity",
]
with open(per_query_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=per_query_headers)
    writer.writeheader()
    for r in records:
        writer.writerow({k: r.get(k, "") for k in per_query_headers})

# Markdown comparison tables for easy reading/share.
md_path = os.path.join(ROOT, "NAIVE_RAG_METRIC_COMPARISON_TABLES.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Naive RAG Metric Comparison Tables\n\n")

    f.write("## Aggregate Metrics\n\n")
    f.write("| Metric | Value |\n")
    f.write("|---|---:|\n")
    for k in agg_keys:
        f.write(f"| {k} | {agg.get(k, 0.0):.4f} |\n")

    f.write("\n## Per-Query Metric Comparison\n\n")
    f.write("| QID | Doc | Token F1 | Faithfulness | Context Rel | Answer Rel | Utility | Accuracy | Latency (s) | Top Chunk | Top Similarity | Question |\n")
    f.write("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|\n")
    for r in records:
        q = (r.get("question", "") or "").replace("|", "\\|")
        f.write(
            "| {id} | {doc} | {f1:.3f} | {faith:.3f} | {ctx:.3f} | {ans:.3f} | {util:.3f} | {acc:.1f} | {lat:.3f} | {chunk} | {sim:.4f} | {q} |\n".format(
                id=r.get("id", ""),
                doc=r.get("doc_id", ""),
                f1=r.get("token_f1", 0.0),
                faith=r.get("faithfulness", 0.0),
                ctx=r.get("context_relevance", 0.0),
                ans=r.get("answer_relevance", 0.0),
                util=r.get("utility_score", 0.0),
                acc=r.get("accuracy", 0.0),
                lat=r.get("latency_s", 0.0),
                chunk=r.get("top_chunk_id", ""),
                sim=r.get("top_similarity", 0.0),
                q=q,
            )
        )

print("Generated:")
print(f"- {md_path}")
print(f"- {agg_csv}")
print(f"- {per_query_csv}")
print(f"- {os.path.join(PLOTS_DIR, '01_metric_bar.png')}")
print(f"- {os.path.join(PLOTS_DIR, '02_per_query_lines.png')}")
print(f"- {os.path.join(PLOTS_DIR, '03_heatmap.png')}")
print(f"- {os.path.join(PLOTS_DIR, '04_score_distributions.png')}")
print(f"- {os.path.join(PLOTS_DIR, '05_metric_correlation.png')}")
print(f"- {os.path.join(PLOTS_DIR, '06_latency_vs_utility.png')}")
print(f"- {os.path.join(PLOTS_DIR, '07_doc_level_summary.png')}")
