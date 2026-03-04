from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS


def build_hybrid_retriever(vectorstore: FAISS, chunks, k=5):
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = k
    faiss_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": 20}
    )

    def hybrid_retrieve(query: str):
        semantic_docs = faiss_retriever.invoke(query)
        keyword_docs = bm25_retriever.invoke(query)

        # Merge and deduplicate
        seen = set()
        combined = []
        for doc in semantic_docs + keyword_docs:
            key = doc.page_content[:100]
            if key not in seen:
                seen.add(key)
                combined.append(doc)
        return combined[:k]

    return hybrid_retrieve


def filter_irrelevant(docs, query: str, threshold=0.3):
    query_words = set(query.lower().split())
    filtered = []
    for doc in docs:
        doc_words = set(doc.page_content.lower().split())
        overlap = len(query_words & doc_words) / max(len(query_words), 1)
        if overlap >= threshold or len(filtered) < 2:
            filtered.append(doc)
    return filtered