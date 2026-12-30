"""
rag_core.py
-----------
Shared RAG pipeline logic used by both app.py (the Streamlit chat UI) and
eval.py (the RAGAS evaluation script). Pulling this out into one place means
whatever you evaluate is exactly what the app actually runs.

Two retrieval modes are supported so you can benchmark one against the other:
  - "baseline": plain FAISS vector similarity search (what app.py used originally)
  - "reranked": FAISS retrieves a wider candidate pool, then a cross-encoder
                reranker re-scores and keeps the best k

You don't need to touch this file to run things day-to-day — app.py and
eval.py both import from here.
"""

import os

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

PROMPT_TEMPLATE = """You are a helpful assistant answering questions about a PDF document.
Use ONLY the context below to answer. If the answer isn't in the context, say you
don't know based on the document — do not make things up.

Context:
{context}

Question: {question}

Answer clearly and concisely, and mention which part of the document it came from if relevant.
"""

QA_PROMPT = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])

# Lazy import: only needed for "reranked" mode, and only pulled in if used,
# so app.py / baseline-only eval runs don't need it installed.
_reranker_model = None


def _get_reranker():
    global _reranker_model
    if _reranker_model is None:
        from sentence_transformers import CrossEncoder
        # Small, fast cross-encoder, good quality/latency tradeoff for this scale.
        _reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker_model


def build_vectorstore(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 150):
    """Load a PDF, split into chunks, embed, and store in FAISS."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(pages)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, len(chunks)


def retrieve(vectorstore, question: str, k: int = 4, mode: str = "baseline", candidate_pool: int = 20):
    """
    Retrieve the top-k chunks for a question.

    mode="baseline": straight FAISS similarity search, top k.
    mode="reranked": FAISS pulls `candidate_pool` candidates, a cross-encoder
                      reranker scores (question, chunk) pairs, and the best k
                      by reranker score are kept. Usually more precise because
                      the cross-encoder actually reads both texts together,
                      instead of comparing embedding vectors.
    """
    if mode == "baseline":
        return vectorstore.similarity_search(question, k=k)

    if mode == "reranked":
        candidates = vectorstore.similarity_search(question, k=candidate_pool)
        if not candidates:
            return []
        reranker = _get_reranker()
        pairs = [[question, doc.page_content] for doc in candidates]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[:k]]

    raise ValueError(f"Unknown retrieval mode: {mode}")


def answer_question(vectorstore, question: str, k: int = 4, mode: str = "baseline",
                     model_name: str = "gemini-1.5-flash"):
    """
    Full pipeline for one question: retrieve chunks (using the given mode),
    then ask the LLM to answer using only those chunks.

    Returns (answer_text, list_of_source_documents) so callers can display
    sources (app.py) or feed contexts into RAGAS (eval.py).
    """
    docs = retrieve(vectorstore, question, k=k, mode=mode)
    context = "\n\n".join(doc.page_content for doc in docs)

    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
    prompt = QA_PROMPT.format(context=context, question=question)
    response = llm.invoke(prompt)
    answer = response.content if hasattr(response, "content") else str(response)

    return answer, docs
