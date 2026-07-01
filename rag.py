"""
utils/rag.py

WHAT THIS FILE DOES:
Loads the FAISS vector store (built by data/build_knowledge_base.py)
and retrieves relevant context chunks for a given lab parameter or
question. This context gets injected into the LLM prompt so explanations
are grounded in real source material rather than purely the model's
training data - this is the actual "RAG" in your project, not just a
buzzword.

WHY THIS IS A SEPARATE STEP FROM lab_parser.py:
Keeping retrieval separate from generation means you can test and
debug each independently - e.g. you can check "did retrieval pull the
right chunks?" without also wondering if the LLM hallucinated. This
separation of concerns is also just a cleaner story to explain in an
interview.
"""

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTORSTORE_DIR = os.path.join(BASE_DIR, "data", "vectorstore")

_embeddings = None
_vectorstore = None


def _get_embeddings():
    """Lazy-loads the embedding model once per process (it's not free to load)."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _embeddings


def load_vectorstore():
    """
    Lazy-loads the FAISS index from disk once per process.
    Returns None if the vectorstore hasn't been built yet (i.e. the
    user hasn't run data/build_knowledge_base.py) - callers should
    handle None gracefully and fall back to ungrounded explanation
    rather than crashing the app.
    """
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    if not os.path.isdir(VECTORSTORE_DIR) or not os.listdir(VECTORSTORE_DIR):
        return None

    embeddings = _get_embeddings()
    _vectorstore = FAISS.load_local(
        VECTORSTORE_DIR, embeddings, allow_dangerous_deserialization=True
    )
    return _vectorstore


def retrieve_context(query: str, k: int = 2) -> list[dict]:
    """
    Retrieves the top-k most relevant chunks for a query string.

    Returns a list of {"content": str, "source": str} dicts, or an
    empty list if the vectorstore isn't built yet.

    k=2 matches the original plan's design choice - small enough to
    keep prompts short and cheap, large enough to usually catch the
    right reference range or guideline snippet.
    """
    vectorstore = load_vectorstore()
    if vectorstore is None:
        return []

    results = vectorstore.similarity_search(query, k=k)
    return [
        {"content": doc.page_content, "source": doc.metadata.get("source", "unknown")}
        for doc in results
    ]


def format_context_for_prompt(context_chunks: list[dict]) -> str:
    """
    Formats retrieved chunks into a string block ready to inject into
    an LLM system/user prompt.
    """
    if not context_chunks:
        return ""

    lines = ["Relevant reference information:"]
    for chunk in context_chunks:
        lines.append(f"- ({chunk['source']}) {chunk['content']}")
    return "\n".join(lines)