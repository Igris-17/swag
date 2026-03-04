import re
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)              # collapse whitespace
    text = re.sub(r'\.{2,}', '', text)            # remove ellipsis artifacts
    text = re.sub(r'(\d)\s+(\d)', r'\1\2', text)  # fix split numbers
    text = text.strip()
    return text


def load_and_chunk(pdf_path: str, chunk_size=800, chunk_overlap=150):
    loader = PyMuPDFLoader(pdf_path)
    raw_docs = loader.load()

    # Clean each page
    for doc in raw_docs:
        doc.page_content = clean_text(doc.page_content)
        doc.metadata["source"] = Path(pdf_path).name

    # Logical chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"[Ingestion] Total chunks created: {len(chunks)}")
    return chunks