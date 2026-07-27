from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

os.environ["LANGSMITH_PROJECT"] = "sequential llm workflow"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    print("GROQ_API_KEY not found in environment.")
    raise EnvironmentError("Please provide GROQ_API_KEY in .env file")


prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

try:
    llm1 = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=GROQ_API_KEY,
        temperature=0.7,
        reasoning_format="hidden",
    )

    llm2 = ChatGroq(
        model="qwen/qwen3.6-27b",
        api_key=GROQ_API_KEY,
        temperature=0.3,
        reasoning_format="hidden",
    )

    print("Groq LLM initialized successfully.")

except Exception:
    print("Failed to initialize Groq client.")
    raise

parser = StrOutputParser()

chain = prompt1 | llm1 | parser | prompt2 | llm2 | parser

config = {
    "tags": ["sequential chain","report generation","summarization"],
    "metadata":{
        "model1":"openai/gpt-oss-120b",
        "temp1":0.7,
        "model2":"qwen/qwen3.6-27b",
        "temp2":0.3,
        "parser":"string output parser",
    }
    
}

result = chain.invoke({'topic': 'devops + cloud topic list only backend'}, config=config)
print(result)
