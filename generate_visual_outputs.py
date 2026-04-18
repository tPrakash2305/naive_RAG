import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd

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
REPORTS_DIR = os.path.join(ROOT, "reports")

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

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

# Ensure chart assets exist in project-local plots/ for visual report embedding.
plot_metric_bar(agg, save_path=os.path.join(PLOTS_DIR, "01_metric_bar.png"))
plot_per_query_lines(records, save_path=os.path.join(PLOTS_DIR, "02_per_query_lines.png"))
plot_heatmap(records, save_path=os.path.join(PLOTS_DIR, "03_heatmap.png"))
plot_score_distributions(records, save_path=os.path.join(PLOTS_DIR, "04_score_distributions.png"))
plot_metric_correlation(records, save_path=os.path.join(PLOTS_DIR, "05_metric_correlation.png"))
plot_latency_vs_utility(records, save_path=os.path.join(PLOTS_DIR, "06_latency_vs_utility.png"))
plot_doc_level_summary(records, save_path=os.path.join(PLOTS_DIR, "07_doc_level_summary.png"))

agg_order = [
  "accuracy",
    "token_f1",
    "token_precision",
    "token_recall",
    "faithfulness",
    "context_relevance",
    "answer_relevance",
    "utility_score",
]

agg_df = pd.DataFrame(
    [{"Metric": k, "Value": round(float(agg.get(k, 0.0)), 4)} for k in agg_order]
)

per_query_df = pd.DataFrame(
    [
        {
            "QID": r.get("id", ""),
            "Doc": r.get("doc_id", ""),
            "Question": r.get("question", ""),
            "Token F1": round(float(r.get("token_f1", 0.0)), 3),
            "Faithfulness": round(float(r.get("faithfulness", 0.0)), 3),
            "Context Rel": round(float(r.get("context_relevance", 0.0)), 3),
            "Answer Rel": round(float(r.get("answer_relevance", 0.0)), 3),
            "Utility": round(float(r.get("utility_score", 0.0)), 3),
            "Accuracy": round(float(r.get("accuracy", 0.0)), 3),
            "Latency (s)": round(float(r.get("latency_s", 0.0)), 3),
            "Top Chunk": r.get("top_chunk_id", ""),
            "Top Similarity": round(float(r.get("top_similarity", 0.0)), 4),
        }
        for r in records
    ]
)

# Create visual PNG table for aggregate metrics.
fig, ax = plt.subplots(figsize=(8, 4.2), facecolor="#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.axis("off")
tbl = ax.table(
    cellText=agg_df.values,
    colLabels=agg_df.columns,
    colLoc="center",
    cellLoc="center",
    loc="center",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 1.5)
for (row, col), cell in tbl.get_celld().items():
  if row == 0:
    cell.set_text_props(color="#111827", weight="bold")
    cell.set_facecolor("#E5E7EB")
  else:
    cell.set_text_props(color="#1F2937")
    cell.set_facecolor("#FFFFFF")
  cell.set_edgecolor("#CBD5E1")
agg_png = os.path.join(REPORTS_DIR, "aggregate_metrics_table.png")
fig.savefig(agg_png, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
plt.close(fig)

# Create visual PNG table for per-query metrics.
fig_h = max(8, 0.35 * len(per_query_df) + 1.5)
fig, ax = plt.subplots(figsize=(18, fig_h), facecolor="#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.axis("off")
preview_cols = [
    "QID",
    "Doc",
    "Token F1",
    "Faithfulness",
    "Context Rel",
    "Answer Rel",
    "Utility",
    "Latency (s)",
    "Top Chunk",
]
preview_df = per_query_df[preview_cols]
tbl = ax.table(
    cellText=preview_df.values,
    colLabels=preview_df.columns,
    colLoc="center",
    cellLoc="center",
    loc="center",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1, 1.15)
for (row, col), cell in tbl.get_celld().items():
  if row == 0:
    cell.set_text_props(color="#111827", weight="bold")
    cell.set_facecolor("#E5E7EB")
  else:
    cell.set_text_props(color="#1F2937")
    cell.set_facecolor("#FFFFFF")
  cell.set_edgecolor("#CBD5E1")
per_query_png = os.path.join(REPORTS_DIR, "per_query_metrics_table.png")
fig.savefig(per_query_png, dpi=160, bbox_inches="tight", facecolor="#FFFFFF")
plt.close(fig)

# Build a styled HTML report.
run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

agg_cards = "".join(
    f"<div class='card'><div class='metric'>{m}</div><div class='value'>{v:.4f}</div></div>"
    for m, v in [(k, float(agg.get(k, 0.0))) for k in agg_order]
)

html = f"""
<!doctype html>
<html lang='en'>
<head>
  <meta charset='utf-8' />
  <meta name='viewport' content='width=device-width, initial-scale=1' />
  <title>Naive RAG Visual Report</title>
  <style>
    :root {{
      --bg: #F3F6FB;
      --panel: #FFFFFF;
      --panel2: #F8FAFC;
      --text: #1F2937;
      --muted: #64748B;
      --accent: #0F766E;
      --grid: #CBD5E1;
    }}
    body {{
      margin: 0;
      font-family: 'Segoe UI', Tahoma, sans-serif;
      background: radial-gradient(circle at top right, #E2E8F0, var(--bg));
      color: var(--text);
    }}
    .wrap {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 24px;
    }}
    h1, h2 {{ margin: 0 0 12px 0; }}
    .sub {{ color: var(--muted); margin-bottom: 20px; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px;
      margin-bottom: 24px;
    }}
    .card {{
      background: linear-gradient(145deg, var(--panel), var(--panel2));
      border: 1px solid var(--grid);
      border-radius: 10px;
      padding: 12px;
    }}
    .metric {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.8px; }}
    .value {{ font-size: 26px; font-weight: 700; color: var(--accent); margin-top: 4px; }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 14px;
      margin-bottom: 24px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--grid);
      border-radius: 10px;
      padding: 12px;
    }}
    .panel img {{ width: 100%; height: auto; border-radius: 8px; }}
    .tbl {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      overflow: hidden;
      border-radius: 8px;
    }}
    .tbl th, .tbl td {{
      border: 1px solid var(--grid);
      padding: 8px;
      text-align: center;
    }}
    .tbl th {{ background: #E5E7EB; color: #111827; position: sticky; top: 0; }}
    .scroll {{ max-height: 560px; overflow: auto; }}
    .q {{ text-align: left; min-width: 380px; }}
    .foot {{ color: var(--muted); font-size: 12px; margin-top: 18px; }}
  </style>
</head>
<body>
  <div class='wrap'>
    <h1>Naive RAG Visual Report</h1>
    <div class='sub'>Generated at {run_ts}</div>

    <h2>Aggregate Metric Cards</h2>
    <div class='cards'>{agg_cards}</div>

    <h2>Visualization Charts</h2>
    <div class='grid'>
      <div class='panel'><img src='../plots/01_metric_bar.png' alt='Aggregate Metric Bar Chart' /></div>
      <div class='panel'><img src='../plots/02_per_query_lines.png' alt='Per Query Performance Chart' /></div>
      <div class='panel'><img src='../plots/03_heatmap.png' alt='Heatmap Chart' /></div>
    </div>

    <h2>General Model Diagnostics</h2>
    <div class='grid'>
      <div class='panel'><img src='../plots/04_score_distributions.png' alt='Score Distribution Overview' /></div>
      <div class='panel'><img src='../plots/05_metric_correlation.png' alt='Metric Correlation Map' /></div>
      <div class='panel'><img src='../plots/06_latency_vs_utility.png' alt='Latency vs Utility Tradeoff' /></div>
      <div class='panel'><img src='../plots/07_doc_level_summary.png' alt='Doc Level Performance Summary' /></div>
    </div>

    <h2>Aggregate Metrics Table</h2>
    <div class='panel'>
      <img src='aggregate_metrics_table.png' alt='Aggregate Metrics Table Image' />
    </div>

    <h2>Per-Query Metric Comparison Table</h2>
    <div class='panel'>
      <div class='scroll'>
        {per_query_df.to_html(index=False, classes='tbl', border=0, justify='center')}
      </div>
    </div>

    <h2>Per-Query Table Snapshot (Image)</h2>
    <div class='panel'>
      <img src='per_query_metrics_table.png' alt='Per Query Metrics Table Image' />
    </div>

    <div class='foot'>This report is generated from eval_results.json and local plots assets.</div>
  </div>
</body>
</html>
"""

# Make question column left-aligned in HTML table.
html = html.replace('<th>Question</th>', '<th class="q">Question</th>')
html = html.replace('<td>', '<td class="q">', 1)

report_html = os.path.join(REPORTS_DIR, "naive_rag_visual_report.html")
with open(report_html, "w", encoding="utf-8") as f:
    f.write(html)

print("Generated visual outputs:")
print(f"- {report_html}")
print(f"- {agg_png}")
print(f"- {per_query_png}")
print(f"- {os.path.join(PLOTS_DIR, '01_metric_bar.png')}")
print(f"- {os.path.join(PLOTS_DIR, '02_per_query_lines.png')}")
print(f"- {os.path.join(PLOTS_DIR, '03_heatmap.png')}")
print(f"- {os.path.join(PLOTS_DIR, '04_score_distributions.png')}")
print(f"- {os.path.join(PLOTS_DIR, '05_metric_correlation.png')}")
print(f"- {os.path.join(PLOTS_DIR, '06_latency_vs_utility.png')}")
print(f"- {os.path.join(PLOTS_DIR, '07_doc_level_summary.png')}")
