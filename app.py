"""
app.py
======
Streamlit interactive interface for the Naive RAG pipeline.

Run:  streamlit run app.py
"""

import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
logging.basicConfig(level=logging.INFO)

import streamlit as st

# ─── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Naive RAG | Insurance Policy QA",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; }
.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #0f3460;
    border-radius: 8px;
    padding: 16px;
    text-align: center;
    color: white;
}
.metric-val { font-size: 2rem; font-weight: 600; color: #4ECDC4; }
.metric-lbl { font-size: 0.75rem; color: #aaa; letter-spacing: 1px; text-transform: uppercase; }
.chunk-card {
    background: #0F1117;
    border-left: 3px solid #4ECDC4;
    border-radius: 4px;
    padding: 12px;
    margin: 8px 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    color: #ccc;
}
.answer-box {
    background: linear-gradient(135deg, #0F1117, #1a1a2e);
    border: 1px solid #4ECDC4;
    border-radius: 8px;
    padding: 20px;
    color: #fff;
    font-size: 1.05rem;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)


# ─── Cached pipeline init ─────────────────────────────────────
@st.cache_resource
def init_pipeline():
    from data_loader import load_dataset_with_fallback, extract_texts_and_qa
    from rag_pipeline import build_chunk_corpus, NaiveRAGPipeline
    docs = load_dataset_with_fallback()
    texts, qa_pairs = extract_texts_and_qa(docs)
    corpus = build_chunk_corpus(texts, chunk_size=120, overlap=20)
    pipeline = NaiveRAGPipeline(corpus, top_k=5)
    return pipeline, qa_pairs, len(corpus)


@st.cache_data
def load_eval_results():
    path = os.path.join(os.path.dirname(__file__), "eval_results.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ─── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Naive RAG")
    st.markdown("*Insurance Policy QA System*")
    st.divider()

    top_k = st.slider("Retrieved chunks (K)", 1, 8, 4)
    st.divider()

    st.markdown("#### 📋 Sample Questions")
    sample_qs = [
        "What is the waiting period for pre-existing diseases?",
        "How does the no-claim bonus work?",
        "What is covered under trip cancellation?",
        "Is earthquake covered in home insurance?",
        "What are the exclusions in motor insurance?",
        "How many critical illnesses are covered under Critical Illness Rider?",
        "What is the compulsory deductible for cars above 1500cc?",
        "What documents are needed for reimbursement claims?",
    ]
    selected_sample = st.selectbox("Load sample", ["— choose —"] + sample_qs)
    st.divider()
    st.markdown("**Architecture:** Naive RAG  \n**Embeddings:** TF-IDF + LSA  \n**Vector DB:** FAISS  \n**LLM:** Claude Sonnet")


# ─── Main area ────────────────────────────────────────────────
st.markdown("# 🛡️ Naive RAG — Insurance Policy QA")
st.markdown("Ask questions about insurance policies. The system retrieves relevant document chunks and generates answers using an LLM.")
st.divider()

# ── Init ──────────────────────────────────────────────────────
with st.spinner("⚙️ Initialising RAG pipeline …"):
    pipeline, qa_pairs, n_chunks = init_pipeline()

pipeline.top_k = top_k

st.success(f"✅ Pipeline ready — {n_chunks} chunks indexed | {len(qa_pairs)} QA pairs loaded")

# ── Query input ───────────────────────────────────────────────
col1, col2 = st.columns([4, 1])
with col1:
    default_q = selected_sample if selected_sample != "— choose —" else ""
    query = st.text_input(
        "Enter your insurance question:",
        value=default_q,
        placeholder="e.g. What is the no-claim bonus after 5 years?",
    )
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    ask_btn = st.button("🔍 Ask", use_container_width=True)

# ── Results ───────────────────────────────────────────────────
if ask_btn and query.strip():
    with st.spinner("Retrieving and generating …"):
        result = pipeline.answer(query)

    st.markdown("### 💬 Answer")
    st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)
    st.caption(f"Latency: {result['latency_s']}s")

    st.divider()
    st.markdown(f"### 📄 Retrieved Chunks (top {top_k})")

    cols = st.columns(min(top_k, 2))
    for i, chunk in enumerate(result["retrieved_chunks"]):
        with cols[i % 2]:
            score = chunk["similarity_score"]
            color = "#4ECDC4" if score > 0.3 else ("#FFEAA7" if score > 0.15 else "#FF6B6B")
            st.markdown(
                f'<div class="chunk-card">'
                f'<div style="color:{color}; font-weight:600; margin-bottom:6px;">'
                f'[{score:.4f}] {chunk["chunk_id"]} — {chunk["title"]}</div>'
                f'{chunk["text"][:280]}…</div>',
                unsafe_allow_html=True,
            )

    # Inline metrics
    from evaluation import evaluate_single
    # find matching qa pair if possible
    gt_match = next((q["answer"] for q in qa_pairs if q["question"].lower() in query.lower()
                     or query.lower() in q["question"].lower()), None)
    if gt_match:
        from evaluation import evaluate_single
        metrics = evaluate_single(result, gt_match)
        st.divider()
        st.markdown("### 📊 Live Evaluation Metrics")
        m_cols = st.columns(5)
        metric_display = [
            ("Token F1", "token_f1"), ("Faithfulness", "faithfulness"),
            ("Ctx Relevance", "context_relevance"), ("Ans Relevance", "answer_relevance"),
            ("Utility", "utility_score"),
        ]
        for col, (label, key) in zip(m_cols, metric_display):
            with col:
                val = metrics.get(key, 0.0)
                st.metric(label, f"{val:.3f}")
        st.info(f"**Ground truth:** {gt_match}")


# ─── Evaluation Dashboard ─────────────────────────────────────
st.divider()
with st.expander("📊 Full Evaluation Dashboard", expanded=False):
    eval_data = load_eval_results()
    if eval_data:
        agg = eval_data["aggregate"]
        records = eval_data["records"]

        st.markdown("#### Aggregate Metrics")
        metric_cols = st.columns(6)
        display_metrics = [
            ("Exact Match", "exact_match", "#FF6B6B"),
            ("Token F1", "token_f1", "#4ECDC4"),
            ("Faithfulness", "faithfulness", "#45B7D1"),
            ("Ctx Relevance", "context_relevance", "#96CEB4"),
            ("Ans Relevance", "answer_relevance", "#FFEAA7"),
            ("Utility Score", "utility_score", "#DDA0DD"),
        ]
        for col, (label, key, color) in zip(metric_cols, display_metrics):
            with col:
                val = agg.get(key, 0.0)
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-val" style="color:{color}">{val:.3f}</div>'
                    f'<div class="metric-lbl">{label}</div></div>',
                    unsafe_allow_html=True,
                )

        st.divider()
        st.markdown("#### Per-Query Results")
        import pandas as pd
        df = pd.DataFrame([{
            "Q": f"Q{r['id']}",
            "Question": r["question"][:55] + "…" if len(r["question"]) > 55 else r["question"],
            "Token F1": round(r["token_f1"], 3),
            "Faithfulness": round(r["faithfulness"], 3),
            "Ctx Rel": round(r["context_relevance"], 3),
            "Ans Rel": round(r["answer_relevance"], 3),
            "Utility": round(r["utility_score"], 3),
        } for r in records])
        st.dataframe(df, use_container_width=True)

        st.divider()
        st.markdown("#### Evaluation Plots")
        plot_dir = os.path.join(os.path.dirname(__file__), "plots")
        plots = [
            ("01_metric_bar.png", "Aggregate Metric Comparison"),
            ("02_per_query_lines.png", "Per-Query Performance"),
            ("03_heatmap.png", "Relevance × Faithfulness Heatmap"),
        ]
        plot_cols = st.columns(3)
        for col, (fname, title) in zip(plot_cols, plots):
            path = os.path.join(plot_dir, fname)
            if os.path.exists(path):
                with col:
                    st.image(path, caption=title, use_container_width=True)
    else:
        st.warning("Run `python main.py` first to generate evaluation results.")

# ─── Analysis section ─────────────────────────────────────────
st.divider()
with st.expander("🔬 Analysis: Why Naive RAG Falls Short", expanded=False):
    st.markdown("""
### Observed Limitations of Naive RAG

#### 1. Irrelevant Retrieval (Context Relevance ≈ 0.27)
TF-IDF + LSA embeddings match surface-level keyword overlap rather than semantic meaning.
A query like *"How does NCB work?"* may retrieve chunks about general bonus clauses
rather than the specific no-claim bonus section, because "NCB" is an abbreviation
the model never saw in training.

#### 2. Weak Grounding / Faithfulness (≈ 0.36)
The retrieval-only fallback answers (full chunk text) contain more content than
the concise ground truth answers, leading to weak faithfulness scores.
The system includes surrounding context not asked for, diluting relevance.

#### 3. No Re-ranking
Naive RAG ranks by single-vector cosine similarity. It cannot differentiate:
- A chunk that *mentions* a concept vs one that *explains* it
- A precise clause vs a vague policy overview

#### 4. Fixed Chunk Boundaries
Splitting on token count breaks semantic units — a key fact about a deductible
may be split across two chunks, neither of which alone answers the question.

#### 5. No Query Expansion or Reformulation
If the user asks "NCB discount" but the document says "no-claim bonus", Naive RAG
may fail to retrieve the right chunk due to lexical mismatch.

#### 6. Low Exact Match (0.0)
Exact match is 0 because even correct answers differ in phrasing from ground truth
— this is expected in any generative system, not a failure mode per se.

### Metrics Summary
| Metric | Score | Interpretation |
|--------|-------|----------------|
| Exact Match | 0.000 | Expected — generative answers rarely match verbatim |
| Token F1 | 0.195 | Moderate overlap; key terms present but extra noise |
| Faithfulness | 0.361 | Answer partially grounded but includes irrelevant context |
| Context Relevance | 0.267 | Retrieval often misses the most targeted clause |
| Answer Relevance | 0.321 | Answers address the topic but lack precision |
| **Utility Score** | **0.258** | **Overall: poor-to-moderate for production use** |

### Why Advanced RAG is Needed
- **Semantic embeddings** (e.g., BGE, E5, OpenAI ada-002) outperform TF-IDF
- **Re-ranking** (cross-encoders) dramatically improves chunk relevance
- **HyDE** (Hypothetical Document Embeddings) bridges lexical gaps
- **Query decomposition** handles multi-hop insurance questions
- **Metadata filtering** (by policy type, section) constrains retrieval scope
    """)

st.markdown("---")
st.markdown("*Naive RAG Pipeline | Insurance Policy QA | Built with FAISS + Anthropic Claude*")
