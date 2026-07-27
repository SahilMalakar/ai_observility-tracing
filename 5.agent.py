from __future__ import annotations

import os
import requests

from dotenv import load_dotenv
from tavily import TavilyClient

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq

load_dotenv()

os.environ["LANGSMITH_PROJECT"] = "tool calling agent workflow"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")
if not WEATHERSTACK_API_KEY:
    raise ValueError("WEATHERSTACK_API_KEY not found in .env")
if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY not found in .env")

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="qwen/qwen3.6-27b",
    temperature=0,
)

tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

@tool
def tavily_search(query: str) -> str:
    """Search the web for live information."""
    result = tavily_client.search(
        query=query[:400],
        search_depth="basic",
        max_results=3,
        include_answer=True,
    )
    return result.get("answer") or str(result.get("results", []))[:1000]

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    response = requests.get(
        "https://api.weatherstack.com/current",
        params={"access_key": WEATHERSTACK_API_KEY, "query": city},
        timeout=10,
    )
    response.raise_for_status()
    return response.text

tools = [tavily_search, get_weather]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful assistant. Use tools when needed.",
)

query = "what is the current temperature of Lumding."

result = agent.invoke(
    {"messages": [{"role": "user", "content": query}]}
)

print(result["messages"][-1].content_blocks)