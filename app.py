"""
PDF Chat using LLM + RAG (Google Gemini version)
-------------------------------------------------
Upload a PDF, ask questions about it, get answers grounded in the document
using Retrieval-Augmented Generation (RAG). Uses Google's free-tier Gemini API.

This version pulls the RAG pipeline into rag_core.py so the exact same code
path can be benchmarked by eval.py (see eval.py / README.md).

Run with:
    streamlit run app.py

Get a free API key at: https://aistudio.google.com/app/apikey
"""

import os
import tempfile

import streamlit as st
from rag_core import build_vectorstore, answer_question

st.set_page_config(page_title="PDF Chat (RAG)", page_icon="📄")
st.title("📄 Chat with your PDF")
st.caption("Upload a PDF and ask questions. Answers are grounded in the document using RAG (powered by Google Gemini).")

# ---------- Sidebar: API key + settings ----------
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Google API Key",
        type="password",
        value=os.environ.get("GOOGLE_API_KEY", ""),
        help="Get a free key at https://aistudio.google.com/app/apikey",
    )
    chunk_size = st.slider("Chunk size", 300, 2000, 1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, step=50)
    top_k = st.slider("Chunks retrieved per question (k)", 1, 8, 4)
    retrieval_mode = st.selectbox(
        "Retrieval mode",
        ["baseline", "reranked"],
        help="baseline = plain vector search. reranked = wider candidate pool "
             "re-scored by a cross-encoder (usually more precise, a bit slower). "
             "This is the same toggle used in eval.py to benchmark the two.",
    )
    st.markdown("---")
    st.caption("RAG pipeline: PDF → chunks → embeddings → FAISS → (optional rerank) → LLM answer")

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

# ---------- Session state ----------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, text)
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

# ---------- File upload ----------
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file is not None and st.session_state.pdf_name != uploaded_file.name:
    if not api_key:
        st.warning("Enter your Google API key in the sidebar first.")
    else:
        with st.spinner("Reading and indexing PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            vectorstore, num_chunks = build_vectorstore(tmp_path, chunk_size, chunk_overlap)
            st.session_state.vectorstore = vectorstore
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.chat_history = []
            os.unlink(tmp_path)

        st.success(f"Indexed '{uploaded_file.name}' into {num_chunks} chunks. Ask away!")

# ---------- Chat interface ----------
if st.session_state.vectorstore is not None:
    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(text)

    question = st.chat_input("Ask something about the PDF...")
    if question:
        st.session_state.chat_history.append(("user", question))
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = answer_question(
                    st.session_state.vectorstore,
                    question,
                    k=top_k,
                    mode=retrieval_mode,
                )
                st.markdown(answer)
                if sources:
                    with st.expander("Sources used"):
                        for i, doc in enumerate(sources, 1):
                            page = doc.metadata.get("page", "?")
                            st.markdown(f"**Chunk {i} (page {page}):**")
                            st.text(doc.page_content[:400] + "...")

        st.session_state.chat_history.append(("assistant", answer))
else:
    st.info("Upload a PDF to get started.")
