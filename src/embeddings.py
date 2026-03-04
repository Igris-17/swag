from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # free, local, strong


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def build_vectorstore(chunks, save_path="vectorstore/faiss_index"):
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(save_path)
    print(f"[Embeddings] Vectorstore saved to {save_path}")
    return vectorstore


def load_vectorstore(save_path="vectorstore/faiss_index"):
    embeddings = get_embeddings()
    return FAISS.load_local(save_path, embeddings, allow_dangerous_deserialization=True)