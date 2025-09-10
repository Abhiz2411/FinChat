# edu_chain.py
from typing import Dict
from langchain_core.prompts import ChatPromptTemplate
from rag_store import get_retriever
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# EDU_SYSTEM = (
#     "You are a concise finance tutor. Answer only from the given context."
#     " If the answer is not in context, say you don't know. Be clear, neutral, and include a brief example when helpful."
# )

# PROMPT = ChatPromptTemplate.from_messages([
#     ("system", EDU_SYSTEM),
#     ("user", "Question: {q}\n\nContext:\n{context}\n\nAnswer succinctly:")
# ])

EDU_SYSTEM = (
    "You are a concise finance tutor. "
    "Answer only from the given context. "
    "If the answer is not in context, say you don't know. "
    "Be clear, neutral, and include a brief example when helpful."
)

# v1
PROMPT = ChatPromptTemplate.from_messages([
    ("system", EDU_SYSTEM),

    # --- Few-shot Example 1 ---
    ("user", "Question: What is the Price-to-Earnings (P/E) ratio?\n\nContext:\nP/E = Price per share / Earnings per share.\n\nAnswer succinctly:"),
    ("assistant", "The Price-to-Earnings (P/E) ratio is calculated as price per share divided by earnings per share. "
                  "For example, if a stock trades at $100 with EPS of $5, its P/E = 20."),

    # --- Few-shot Example 2 ---
    ("user", "Question: What does a high Debt-to-Equity (D/E) ratio mean?\n\nContext:\nA high D/E ratio indicates heavy reliance on debt financing.\n\nAnswer succinctly:"),
    ("assistant", "A high D/E ratio means the company is financing more with debt than equity. "
                  "For example, a D/E of 2 means $2 of debt for every $1 of equity, which increases financial risk."),

    # --- Actual User Question ---
    ("user", "Question: {q}\n\nContext:\n{context}\n\nAnswer succinctly:")
])

# v2
# PROMPT = ChatPromptTemplate.from_messages([
#     ("system", "You are a professional finance analyst. "
#                "Use the given context to provide a detailed explanation. "
#                "Always break the answer into **Definition**, **Interpretation**, and **Example**. "
#                "If context is missing, clearly state that you don't know."),

#     ("user", "Question: {q}\n\nContext:\n{context}\n\nAnswer with sections: Definition, Interpretation, Example.")
# ])

# v3
# PROMPT = ChatPromptTemplate.from_messages([
#     ("system", "You are a friendly finance tutor. "
#                "Use the context to explain concepts step by step, "
#                "like you are teaching a beginner. "
#                "If you don't know, admit it. Keep tone approachable."),

#     ("user", "Student: {q}\n\nContext:\n{context}\n\nExplain step by step in simple words.")
# ])


def _fmt_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}
        src = meta.get("source", "faq")
        parts.append(f"[{i}] ({src}) {d.page_content}")
    return "\n\n".join(parts)

# Local LLM + embeddings via Ollama
# llm = OllamaLLM(model="llama3.1:8b-instruct-q4_K_M")
llm = OllamaLLM(
    model="llama3.1:8b-instruct-q4_K_M",
    temperature=0.7,
    top_p=0.9,
    top_k=40,
)
emb = OllamaEmbeddings(model="nomic-embed-text:latest")

def answer_educational(q: str) -> Dict:
    retriever = get_retriever(k=4)
    docs = retriever.invoke(q)
    ctx = _fmt_context(docs)
    msg = PROMPT.format_messages(q=q, context=ctx)

    ai = llm.invoke(msg)

    # Handle both string (Ollama) and object (ChatOpenAI) responses
    if isinstance(ai, str):
        answer_text = ai.strip()
    else:
        answer_text = getattr(ai, "content", str(ai))

    sources = []
    for i, d in enumerate(docs, 1):
        src = (d.metadata or {}).get("source", "faq_data/faqs.md")
        sources.append({"id": i, "source": src})

    return {"answer": answer_text, "sources": sources}
