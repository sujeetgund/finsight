from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
import logging

logger = logging.getLogger(__name__)

class GroundedCheck(BaseModel):
    is_grounded: bool = Field(description="True if the answer is fully supported by the context, False otherwise")

def check_hallucination(context: str, answer: str) -> bool:
    from config import settings
    from langchain_groq import ChatGroq
    
    llm = ChatGroq(
        temperature=0,
        model_name="openai/gpt-oss-20b",
        groq_api_key=settings.GROQ_API_KEY
    )
    
    template = """You are a strict fact-checker. Determine if the given Answer is fully supported by the given Context.
If the Answer contains claims, facts, or numbers not present in the Context, return False.
If the Answer is fully supported by the Context, return True.
If the Answer says "I don't know based on the context" or similar, return True.

Context:
{context}

Answer:
{answer}
"""
    prompt = ChatPromptTemplate.from_template(template)
    
    try:
        structured_llm = llm.with_structured_output(GroundedCheck)
        chain = prompt | structured_llm
        result = chain.invoke({"context": context, "answer": answer})
        return result.is_grounded
    except Exception as e:
        logger.error(f"Hallucination guard error: {e}")
        return False
