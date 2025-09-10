# edu_chain.py
from typing import Dict
from langchain_core.prompts import ChatPromptTemplate
from rag_store import get_retriever
from langchain_ollama import OllamaEmbeddings, OllamaLLM

EDU_SYSTEM = (
    "You are a concise finance tutor. Answer only from the given context."
    " If the answer is not in context, say you don't know. Be clear, neutral, and include a brief example when helpful."
)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", EDU_SYSTEM),
    ("user", "Question: {q}\n\nContext:\n{context}\n\nAnswer succinctly:")
])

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
