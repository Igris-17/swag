from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate


RELEVANCY_PROMPT = PromptTemplate.from_template("""
You are a strict judge. Given the context and answer below, determine:
1. Is the answer fully supported by the context? (yes/no)
2. Does the answer contain any information NOT present in the context? (yes/no)

Context:
{context}

Answer:
{answer}

Respond in this exact format:
SUPPORTED: <yes/no>
HALLUCINATED: <yes/no>
""")


def check_hallucination(answer: str, context: str) -> dict:
    llm = ChatOpenAI(model="openai/gpt-4o-mini", temperature=0)
    chain = RELEVANCY_PROMPT | llm
    result = chain.invoke({"answer": answer, "context": context})
    lines = result.content.strip().splitlines()
    output = {}
    for line in lines:
        if "SUPPORTED:" in line:
            output["supported"] = "yes" in line.lower()
        if "HALLUCINATED:" in line:
            output["hallucinated"] = "yes" in line.lower()
    return output