from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate


REWRITE_PROMPT = PromptTemplate.from_template("""
You are an expert at reformulating questions to retrieve better information 
from a financial annual report document.

Rewrite the user's question to be more specific, formal, and retrieval-friendly.
Return ONLY the rewritten question, nothing else.

Original Question: {question}
Rewritten Question:
""")


def rewrite_query(question: str) -> str:
    llm = ChatOpenAI(model="openai/gpt-4o-mini", temperature=0)
    chain = REWRITE_PROMPT | llm
    result = chain.invoke({"question": question})
    rewritten = result.content.strip()
    print(f"[QueryRewriter] '{question}' → '{rewritten}'")
    return rewritten