# Financial Analyst Agent with RAG, Ollama, and LangGraph

## 📌 Project Overview
This project is a **Financial Analyst AI Agent** that combines:
- **Retrieval-Augmented Generation (RAG)** with FAISS vector database for finance FAQs.
- **LangGraph** for workflow orchestration (routing between educational Q&A and stock analysis).
- **Ollama** for fully local LLM inference (Llama 3.1 8B-Instruct with quantization).
- **Technical indicator tools** (RSI, MACD, VWAP, Stochastic) for stock analysis via `yfinance` and `ta`.
- **Prompt versioning** and **few-shot prompting** for experimentation with styles.
- **RAGAS** evaluation for measuring faithfulness, answer relevancy, and retrieval quality.

The agent can:
1. Answer **educational finance questions** (e.g., *What is ROE?*).
2. Perform **stock analysis** (e.g., *Analyze GOOG*), generating charts and structured analysis.
3. Run fully on **local LLMs (Ollama)** with embeddings from `nomic-embed-text`.

---

## ⚙️ Project Flow
1. **User query** → routed via `router.py`:
   - *Educational intent* → FAQ RAG (`edu_chain.py`).
   - *Analysis intent* → Stock data + indicators (`tools.py`) → LLM analysis (`app.py`).

2. **Educational flow**:
   - Query is embedded → FAISS vector store returns context from `faq_data/`.
   - Context + prompt → LLM generates concise or detailed explanation (few-shot enabled).

3. **Analysis flow**:
   - Extract ticker symbol → fetch stock OHLCV + indicators from Yahoo Finance.
   - Indicators summarized → passed to LLM with structured analyst prompt.
   - LLM generates structured sections: *Overview, Technicals, Risks, Catalysts, Bottom Line*.

4. **Evaluation**:
   - `ragas_eval.py` runs RAGAS metrics to evaluate educational QA pipeline.

---

## 🛠️ Installation

Ensure you have **Ollama** installed and models pulled:
```bash
ollama pull llama3.1:8b-instruct-q4_K_M
ollama pull nomic-embed-text:latest
```

Install dependencies using **uv**:
```bash
uv venv
uv sync
```

If you add new packages, use:
```bash
uv add <package-name>
```

---

## 🚀 Usage

### 1. Ingest FAQ data into FAISS
```bash
# Rebuild vector store from faq_data/
uv run python rag_ingest.py
```

### 2. Run CLI agent
```bash
uv run python app.py --q "What is ROE?"
uv run python app.py --q "Analyze GOOG"
```

### 3. Launch Gradio UI
```bash
uv run python gradio_app.py
```
- Enter educational questions or stock tickers.
- Charts (price, RSI, MACD, stochastic) are plotted automatically.
- Educational answers show citations from vector DB.

### 4. Run RAGAS Evaluation
```bash
uv run python ragas_eval.py
```
Outputs reports in `reports/ragas_scores.csv` and `reports/ragas_report.md`.

---

## 🧪 Experiments

### Few-shot prompting
- 2-shot examples included in `edu_chain.py` prompt.
- Improves consistency of answers with examples.

### Prompt versioning
- Multiple prompt versions (v1, v2, v3) available.
- Switch by passing `version` param in `answer_educational()`.

### Conversational memory
- Can be enabled with `ConversationBufferMemory` in LangChain for follow-up queries.

### Generation parameters
Experiment with:
- `temperature` (0.3–0.7 for finance tasks)
- `top_p` (0.9)
- `top_k` (40)

---

## 📂 Project Structure
```
.
├── app.py              # LangGraph workflow for routing & analysis
├── router.py           # Intent router (educational vs analysis)
├── edu_chain.py        # RAG chain for educational questions
├── rag_ingest.py       # Build FAISS vector DB from faq_data/
├── rag_store.py        # Load retriever from FAISS
├── tools.py            # Stock indicators + yfinance utils
├── gradio_app.py       # Web UI
├── ragas_eval.py       # RAGAS evaluation script
├── faq_data/           # FAQ markdown files
├── reports/            # RAGAS reports & evaluation results
└── prompts/            # Optional: prompt versions
```

---

## 🙌 Usage Notes
- Ollama models run locally — no OpenAI API required.
- For better structured financial analysis, keep prompts clear & structured.
- Re-run `rag_ingest.py` whenever new FAQ docs are added.
- Adjust LLM generation parameters (`temperature`, `top_p`, `top_k`) in `app.py` for experimentation.

---

## 🎯 Ideal Defaults
- LLM: `llama3.1:8b-instruct-q4_K_M`
- Embeddings: `nomic-embed-text:latest`
- Params: `temperature=0.7, top_p=0.9, top_k=40`
