# Naive RAG for Insurance Policy QA

A lightweight Retrieval-Augmented Generation (RAG) project for answering insurance policy questions.

It builds an offline retrieval pipeline (TF-IDF + LSA embeddings with FAISS), evaluates answer quality with custom metrics, generates visual reports, and provides a Streamlit app for interactive querying.

## Project Overview

Core flow:

1. Load policy documents and QA pairs
2. Chunk document text
3. Build embeddings and FAISS index
4. Retrieve top-k chunks per query
5. Generate answer (Anthropic API when available, retrieval-only fallback otherwise)
6. Evaluate quality metrics and produce plots/reports

## Key Files

- `main.py`: End-to-end pipeline runner (data -> retrieval -> evaluation -> plots)
- `app.py`: Streamlit UI
- `data_loader.py`: Dataset loading (with synthetic fallback)
- `rag_pipeline.py`: Chunking, embedding model, FAISS retrieval, answer generation
- `evaluation.py`: Metrics and evaluation utilities
- `visualize.py`: Plot generation functions
- `generate_visual_outputs.py`: Rich visual report generation
- `generate_naive_rag_reports.py`: Additional report generation utilities

## Requirements

- Python 3.10+
- Windows/macOS/Linux
- Optional: Anthropic API access for LLM-generated answers

Python packages used in this project include:

- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `faiss-cpu`
- `streamlit`
- `datasets` (for Hugging Face dataset loading path, with fallback available)

## Setup

Create and activate a virtual environment, then install dependencies.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy pandas matplotlib scikit-learn faiss-cpu streamlit datasets
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib scikit-learn faiss-cpu streamlit datasets
```

## Run the Pipeline

Run the full pipeline:

```bash
python main.py
```

This generates or updates:

- `eval_results.json`
- `plots/` chart images
- `reports/` visual outputs

## Launch the Streamlit App

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit in your browser.

## Evaluation Metrics

The evaluation module computes:

- Accuracy
- Token F1 (plus precision and recall)
- Faithfulness (answer grounded in retrieved context)
- Context relevance
- Answer relevance
- Utility score (weighted aggregate)

## Notes

- If API-based generation is unavailable, the system falls back to retrieval-only output.
- Data loading includes a synthetic fallback, so development can continue offline.
- Generated artifacts (plots, reports, CSV/JSON outputs) are intentionally not committed by default.
