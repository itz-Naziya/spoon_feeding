"""
Lab 1: Building a Research Agent with LangGraph
================================================

Goal: Build a 3-step agent that takes a research question, generates sub-queries,
gathers information for each, and synthesizes a final answer.

This lab teaches:
  - StateGraph: the core LangGraph primitive
  - Nodes (functions that mutate state) and Edges (control flow)
  - The "plan -> act -> synthesize" pattern
  - Why agents are state machines, not just LLM calls in a loop

Prerequisites:
  pip install langgraph langchain-groq python-dotenv
  Create a .env file with:  GROQ_API_KEY=your_key_here
  Get a free key at https://console.groq.com (no credit card required)
"""

import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ---------------------------------------------------------------------------
# 1. Define the State
# ---------------------------------------------------------------------------
# The State is the shared memory of the graph. Every node reads from and
# writes to this state. Think of it as the "scratchpad" your agent uses.
#
# This is the FUNDAMENTAL mental model shift from chatbots:
# A chatbot = function(messages) -> message
# An agent  = state_machine(state) -> state'

class ResearchState(TypedDict):
    question: str           # original user question
    sub_queries: List[str]  # decomposed research questions
    findings: List[str]     # gathered information per sub-query
    answer: str             # final synthesized answer


# ---------------------------------------------------------------------------
# 2. Initialize the LLM
# ---------------------------------------------------------------------------
# Using Groq because it's free, fast (>500 tok/s), and works without a
# credit card. Swap for any LangChain-compatible chat model.

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,           # low temp for planning/synthesis
    api_key=os.environ["GROQ_API_KEY"],
)

"""EXERCISE 4: For each sub-query, gather information using live web search."""

# web_search_tool = TavilySearchResults(max_results=3)



# ---------------------------------------------------------------------------
# 3. Define the Nodes
# ---------------------------------------------------------------------------
# Each node is a plain Python function that takes the state and returns a
# dict with the keys it wants to update. LangGraph merges the updates.

def plan_node(state: ResearchState) -> dict:
    """Decompose the question into 3 focused sub-queries."""
    prompt = f"""You are a research planner. Break the following question into
exactly 3 focused sub-questions that, together, would answer it well.
Return ONE sub-question per line. No numbering, no extra text.

Question: {state['question']}"""

    response = llm.invoke([HumanMessage(content=prompt)])
    sub_queries = [
        line.strip().lstrip("-•0123456789. ")
        for line in response.content.strip().split("\n")
        if line.strip()
    ][:3]

    print(f"\n[PLAN] Sub-queries generated:")
    for i, q in enumerate(sub_queries, 1):
        print(f"   {i}. {q}")

    return {"sub_queries": sub_queries}


def research_node(state: ResearchState) -> dict:
    """For each sub-query, get an answer from the model's knowledge.

    NOTE: In a real production agent you would plug a search tool here
    (Tavily, Serper, web_search, or RAG). For this lab we keep it simple
    and use the LLM's own knowledge so faculty can run without API keys
    for web search. Lab 2 will replace this with proper RAG.
    """
    findings = []
    for i, sq in enumerate(state["sub_queries"], 1):
        print(f"\n[RESEARCH] Sub-query {i}: {sq}")
        response = llm.invoke([
            SystemMessage(content="Answer concisely in 3-4 sentences. "
                                  "If you are unsure, say so explicitly."),
            HumanMessage(content=sq),
        ])
        findings.append(response.content)
        print(f"   -> {response.content[:120]}...")

    return {"findings": findings}


# def research_node(state: ResearchState) -> dict:
#     """EXERCISE 4: For each sub-query, gather information using live web search."""
#     findings = []
#     for i, sq in enumerate(state["sub_queries"], 1):
#         print(f"\n[RESEARCH] Web searching sub-query {i}: {sq}")
#         try:
#             #  THIS IS PART OF EXERCISE 4 (Replacing LLM with live Tavily web search)
#             search_results = web_search_tool.invoke({"query": sq})
            
#             # Combine snippets into a concise context block
#             results_context = "\n".join([
#                 f"- {res['content']} (Source: {res['url']})"
#                 for res in search_results
#             ])
            
#             findings.append(results_context if results_context else "No relevant web results found.")
#             print(f"   -> Successfully extracted web snippets.")
#         except Exception as e:
#             print(f"   -> Search failed (Check your TAVILY_API_KEY): {e}")
#             findings.append("Search failed due to API connection errors.")

#     return {"findings": findings}


#### 2. Add a `critique_node` between research and synthesize that scores each
####    finding 1-5 for relevance and drops any below 3.

def critique_node(state: ResearchState) -> dict:
    """EXERCISE 2: Evaluates findings from 1-5 and filters out low quality answers (< 3)."""
    filtered_sub_queries = []
    filtered_findings = []
    
    print(f"\n[CRITIQUE] Evaluating search relevance...")
    for sq, f in zip(state["sub_queries"], state["findings"]):
        prompt = f"""You are an objective auditor. Score the following research finding from 1 to 5 based on how well it answers the specific sub-query.
        
Sub-Query: {sq}
Finding: {f}

Scoring criteria:
5 - Exceptionally relevant and precise
4 - Good quality, addresses the core query
3 - Marginal quality, provides basic context
2 - Low quality, barely addresses the query
1 - Completely irrelevant or completely blank

Output ONLY a single integer digit representing the score (1, 2, 3, 4, or 5). No markdown formatting or extra remarks."""

        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content.strip()
        
        # Parse output safely using regular expressions
        match = re.search(r'[1-5]', content)
        score = int(match.group()) if match else 3  # Default to 3 if text output is ambiguous
        
        print(f"   Sub-query: '{sq[:40]}...' -> Relevance Score: {score}")
        
        # Filter findings scoring below 3
        if score >= 3:
            filtered_sub_queries.append(sq)
            filtered_findings.append(f)
        else:
            print(f"   ⚠️ [DROPPED] Score {score} is below the threshold of 3.")

    return {"sub_queries": filtered_sub_queries, "findings": filtered_findings}

def synthesize_node(state: ResearchState) -> dict:
    """Combine the findings into one coherent answer."""
    bundled = "\n\n".join(
        f"Sub-question: {sq}\nFinding: {f}"
        for sq, f in zip(state["sub_queries"], state["findings"])
    )

    prompt = f"""You are a research analyst. Synthesize a clear answer to the
ORIGINAL question using ONLY the findings below. If findings conflict or are
uncertain, acknowledge that. Do not invent facts.

ORIGINAL QUESTION: {state['question']}

FINDINGS:
{bundled}

Write a 4-6 sentence answer."""

    response = llm.invoke([HumanMessage(content=prompt)])
    print(f"\n[SYNTHESIZE] Final answer drafted.")
    return {"answer": response.content}


# ---------------------------------------------------------------------------
# 4. Wire the Graph
# ---------------------------------------------------------------------------
# The graph defines the control flow: plan -> research -> synthesize -> END
# This is linear for now. In Lab 3 we'll add conditional edges & loops.

def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("plan", plan_node)
    g.add_node("research", research_node)
    g.add_node("synthesize", synthesize_node)

    g.add_edge(START, "plan")
    g.add_edge("plan", "research")
    g.add_edge("research", "synthesize")
    g.add_edge("synthesize", END)

    return g.compile()

graph = build_graph()
# ---------------------------------------------------------------------------
# 5. Run it
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    graph = build_graph()

    question = "Why are transformer models more effective than RNNs for long-context tasks?"
    print(f"\n{'='*70}\nQUESTION: {question}\n{'='*70}")

    final_state = graph.invoke({
        "question": question,
        "sub_queries": [],
        "findings": [],
        "answer": "",
    })

    print(f"\n{'='*70}\nFINAL ANSWER:\n{'='*70}")
    print(final_state["answer"])
    print(f"\n{'='*70}")


# ---------------------------------------------------------------------------
# EXERCISES for participants
# ---------------------------------------------------------------------------
# 1. Change the prompt in plan_node to ask for 5 sub-queries instead of 3.
#    Run again. Does the final answer get better or just longer?
#
# 2. Add a `critique_node` between research and synthesize that scores each
#    finding 1-5 for relevance and drops any below 3.
#
# 3. Visualize the graph: print(graph.get_graph().draw_ascii())
#    Replace draw_ascii() with draw_mermaid() and paste into mermaid.live
#
# 4. Replace research_node's LLM call with a real web search using the
#    Tavily API (free tier: https://tavily.com).
