import streamlit as st
from dotenv import load_dotenv
from src.ingestion import load_and_chunk
from src.embeddings import build_vectorstore, load_vectorstore
from src.retriever import build_hybrid_retriever, filter_irrelevant
from src.query_rewriter import rewrite_query
from src.chain import build_rag_chain, format_docs
from src.hallucination_guard import check_hallucination
import os

load_dotenv()

st.set_page_config(page_title="Swiggy RAG", page_icon="🍔", layout="wide")
st.title("🍔 Swiggy Annual Report — AI Q&A")
st.caption("Ask anything about Swiggy's Annual Report. Answers are strictly grounded in the document.")

PDF_PATH = "data/swiggy_annual_report.pdf"
VS_PATH = "vectorstore/faiss_index"


@st.cache_resource(show_spinner="Building knowledge base...")
def setup():
    if os.path.exists(VS_PATH):
        vs = load_vectorstore(VS_PATH)
        chunks = load_and_chunk(PDF_PATH)
    else:
        chunks = load_and_chunk(PDF_PATH)
        vs = build_vectorstore(chunks, VS_PATH)
    retriever = build_hybrid_retriever(vs, chunks)
    chain = build_rag_chain(retriever)
    return retriever, chain


retriever, chain = setup()

query = st.text_input("Ask a question:", placeholder="e.g. What was Swiggy's revenue in FY2024?")

if query:
    with st.spinner("Thinking..."):
        rewritten = rewrite_query(query)
        st.info(f"**Rewritten Query:** {rewritten}")

        docs = retriever(rewritten)
        docs = filter_irrelevant(docs, rewritten)

        context_text = format_docs(docs)
        answer = chain(rewritten)

        guard = check_hallucination(answer, context_text)

    st.subheader("Answer")
    if guard.get("hallucinated"):
        st.warning("⚠️ Potential hallucination detected. Treat with caution.")
    st.write(answer)

    with st.expander("📄 Supporting Context"):
        st.text(context_text)

    with st.expander("🔍 Relevancy Check"):
        st.json(guard)