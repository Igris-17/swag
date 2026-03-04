from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


COT_PROMPT = PromptTemplate.from_template("""
You are a precise financial analyst assistant. Answer ONLY based on the context below.
If the answer is not in the context, say: "This information is not available in the Swiggy Annual Report."

Think step by step before answering:
1. Identify which parts of the context are relevant.
2. Extract key facts, figures, or statements.
3. Formulate a clear, concise answer.

Context:
{context}

Question: {question}

Step-by-step reasoning:
Answer:
""")


def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[Page {d.metadata.get('page', '?')}]\n{d.page_content}" for d in docs
    )


def build_rag_chain(retriever):
    llm = ChatOpenAI(model="openai/gpt-4o-mini", temperature=0)
    prompt = COT_PROMPT
    parser = StrOutputParser()

    def chain(question: str) -> str:
        docs = retriever(question)
        context = format_docs(docs)
        formatted = prompt.format(context=context, question=question)
        response = llm.invoke(formatted)
        return parser.invoke(response)

    return chain