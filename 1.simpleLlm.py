import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    print("GROQ_API_KEY not found in environment.")
    raise EnvironmentError("Please provide GROQ_API_KEY in .env file")


# Simple one-line prompt
prompt = PromptTemplate.from_template("{question}")

try:
    llm = ChatGroq(
        model="qwen/qwen3.6-27b",
        api_key=GROQ_API_KEY,
        reasoning_format="hidden",
    )

    print("Groq LLM initialized successfully.")

except Exception:
    print("Failed to initialize Groq client.")
    raise

parser = StrOutputParser()

# Chain: prompt → llm → parser
chain = prompt | llm | parser

# Run it
result = chain.invoke({"question": "give me 5 to 10 line of poem on topic love ?"})
print(result)