import os
import operator
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langsmith import traceable
from langchain_groq import ChatGroq
from langgraph.graph import START, END, StateGraph

# ==========================================================
# Configuration
# ==========================================================

load_dotenv()

os.environ["LANGSMITH_PROJECT"] = "langGraph agent workflow"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")


MODEL_NAME = "openai/gpt-oss-120b"  

llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0,
)

# ==========================================================
# Structured Output Schema
# ==========================================================

class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed feedback")
    score: float = Field(description="Score out of 10", ge=0, le=10)


structured_llm = llm.with_structured_output(EvaluationSchema)

# ==========================================================
# Sample Essay
# ==========================================================

essay ="""India and AI Time

Now world change very fast because new tech call Artificial Intel… something (AI). India also want become big in this AI thing. If work hard, India can go top. But if no careful, India go back.
India have many good. We have smart student, many engine-ear, and good IT peoples. Big company like TCS, Infosys, Wipro already use AI. Government also do program “AI for All”. 
It want AI in farm, doctor place, school and transport. In farm, AI help farmer know when to put seed, when rain come, how stop bug. In health, AI help doctor see sick early.
In school, AI help student learn good. Government office use AI to find bad people and work fast. But problem come also. First is many villager no have phone or internet.
So AI not help them. Second, many people lose job because AI and machine do work. Poor people get more bad. One more big problem is privacy. AI need big big data. Who take care? India still make data rule.
If no strong rule, AI do bad. India must all people together – govern, school, company and normal people. We teach AI and make sure AI not bad. Also talk to other country and learn from them.
If India use AI good way, we become strong, help poor and make better life. But if only rich use AI, and poor no get, then big bad thing happen.So, in short, AI time in India have many hope and many danger.
We must go right road. AI must help all people, not only some. Then India grow big and world say "good job India".
"""

# ==========================================================
# LangGraph State
# ==========================================================

class UPSCState(TypedDict, total=False):
    essay: str

    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str

    overall_feedback: str

    individual_scores: Annotated[List[int], operator.add]
    avg_score: float

# ==========================================================
# Prompt Helper
# ==========================================================

def evaluate_dimension(essay: str, dimension: str) -> EvaluationSchema:

    prompt = f"""
You are a UPSC essay evaluator.

Evaluate the essay based only on {dimension}.

Return:
1. Detailed feedback
2. A score out of 10 as a number. Decimals are allowed.

Essay:
{essay}
"""
    return structured_llm.invoke(prompt)

# ==========================================================
# Evaluation Nodes
# ==========================================================

@traceable(
    name="language_evaluation",
    tags=["language"],
)
def evaluate_language(state: UPSCState):

    result = evaluate_dimension(state["essay"], "Language Quality")

    return {
        "language_feedback": result.feedback,
        "individual_scores": [result.score],
    }


@traceable(
    name="analysis_evaluation",
    tags=["analysis"],
)
def evaluate_analysis(state: UPSCState):

    result = evaluate_dimension(state["essay"], "Depth of Analysis")

    return {
        "analysis_feedback": result.feedback,
        "individual_scores": [result.score],
    }


@traceable(
    name="clarity_evaluation",
    tags=["clarity"],
)
def evaluate_clarity(state: UPSCState):

    result = evaluate_dimension(state["essay"], "Clarity of Thought")

    return {
        "clarity_feedback": result.feedback,
        "individual_scores": [result.score],
    }

# ==========================================================
# Final Summary Node
# ==========================================================

@traceable(
    name="final_evaluation",
    tags=["summary"],
)
def final_evaluation(state: UPSCState):

    summary_prompt = f"""
You are a UPSC examiner.

Summarize the following evaluations into one final review.

Language:
{state["language_feedback"]}

Analysis:
{state["analysis_feedback"]}

Clarity:
{state["clarity_feedback"]}

Give constructive feedback.
"""

    overall_feedback = llm.invoke(summary_prompt).content

    scores = state.get("individual_scores", [])

    average = sum(scores) / len(scores) if scores else 0

    return {
        "overall_feedback": overall_feedback,
        "avg_score": round(average, 2),
    }

# ==========================================================
# Build Graph
# ==========================================================

graph = StateGraph(UPSCState)

graph.add_node("language", evaluate_language)
graph.add_node("analysis", evaluate_analysis)
graph.add_node("clarity", evaluate_clarity)
graph.add_node("summary", final_evaluation)

# Parallel execution

graph.add_edge(START, "language")
graph.add_edge(START, "analysis")
graph.add_edge(START, "clarity")

# Join

graph.add_edge("language", "summary")
graph.add_edge("analysis", "summary")
graph.add_edge("clarity", "summary")

graph.add_edge("summary", END)

workflow = graph.compile()

# ==========================================================
# Run
# ==========================================================

if __name__ == "__main__":

    result = workflow.invoke(
        {"essay": essay},
        config={
            "run_name": "UPSC Essay Evaluation",
            "tags": ["langgraph", "groq", "essay"],
            "metadata": {
                "model": MODEL_NAME,
                "essay_length": len(essay),
            },
        },
    )

    print("\n" + "=" * 60)
    print("LANGUAGE")
    print("=" * 60)
    print(result["language_feedback"])

    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)
    print(result["analysis_feedback"])

    print("\n" + "=" * 60)
    print("CLARITY")
    print("=" * 60)
    print(result["clarity_feedback"])

    print("\n" + "=" * 60)
    print("OVERALL")
    print("=" * 60)
    print(result["overall_feedback"])

    print("\nScores :", result["individual_scores"])
    print("Average:", result["avg_score"])