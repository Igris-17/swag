# 🍔 Swiggy Annual Report — RAG Q&A System

## Source Document
- **Document:** Swiggy Annual Report FY2024  
- **Source:** [https://www.bseindia.com/stockinfo/AnnualReports.html](https://www.bseindia.com/stockinfo/AnnualReports.html)  
- **Format:** PDF

---

## Architecture
```
PDF → Clean & Chunk → Embed (BGE) → FAISS + BM25
         ↓
User Query → Query Rewriter → Hybrid Retriever → Irrelevancy Filter
         ↓
    CoT Prompt + Context → GPT-4o-mini → Answer
         ↓
    Hallucination Guard → Final Output
```

### Pipeline Components

| Component | Description |
|---|---|
| **Ingestion** | PyMuPDF loads PDF; regex cleans artifacts; RecursiveCharacterTextSplitter chunks logically |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (local, free) — normalized for cosine similarity |
| **Vector Store** | FAISS with MMR search for diverse, relevant chunks |
| **Hybrid Retriever** | 60% semantic (FAISS) + 40% keyword (BM25) ensemble |
| **Irrelevancy Filter** | Drops chunks with low query-keyword overlap |
| **Query Rewriter** | GPT-4o-mini rewrites vague queries into retrieval-optimized form |
| **RAG Chain** | Chain-of-Thought prompt forces step-by-step reasoning before answering |
| **Hallucination Guard** | LLM judge checks if answer is fully supported by context |

---

## Setup

### Prerequisites
- Python 3.11+
- [UV](https://github.com/astral-sh/uv) installed
- OpenAI API Key

### Installation
```powershell
uv init swiggy-rag
cd swiggy-rag
uv venv
.venv\Scripts\activate
uv add langchain langchain-community langchain-openai faiss-cpu pypdf pymupdf sentence-transformers openai python-dotenv tiktoken streamlit chromadb rank-bm25
```

### Configure
```env
# .env
OPENAI_API_KEY=your_key_here
```

Place `swiggy_annual_report.pdf` in the `data/` folder.

### Run
```powershell
streamlit run app.py
```

---

## Design Decisions

- **Why BGE embeddings?** Free, local, top-ranked on MTEB leaderboard for retrieval tasks
- **Why hybrid retrieval?** Pure semantic search misses exact financial figures; BM25 catches them
- **Why MMR?** Prevents returning near-duplicate chunks, improving answer coverage
- **Why CoT prompting?** Reduces hallucination by forcing the model to reason from context before concluding
- **Why query rewriting?** User queries like "how much did Swiggy earn" are vague; rewriting improves recall

---

## Limitations
- Answers are limited to content in the provided PDF
- Table/image data may have reduced accuracy due to PDF text extraction limits