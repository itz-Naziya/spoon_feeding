"""
Lab 3: Evaluations for the RAG System
======================================

Goal: Write an automated eval suite that scores the RAG bot on a fixed set
of questions. Measure groundedness, correctness, and refusal behavior.

This lab teaches:
  - Why evals are not unit tests (LLM outputs are non-deterministic)
  - The "LLM-as-judge" pattern for grading open-ended answers
  - Three eval dimensions: correctness, groundedness, refusal
  - Why "vibes-based testing" fails in production

This is the lab that separates demo-grade from production-grade systems.

Run this AFTER build_rag.py has indexed the corpus.
"""

import os
import json
import statistics
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

# Reuse the query pipeline from Lab 2
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "lab2_rag"))
import sys as _sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
_BASE = _HERE.parent
if str(_BASE) not in _sys.path:
    _sys.path.insert(0, str(_BASE))
if str(_BASE / "lab2_rag") not in _sys.path:
    _sys.path.insert(0, str(_BASE / "lab2_rag"))

from lab2_rag.query_rag import load_retriever, answer  # noqa: E402

load_dotenv()


# ---------------------------------------------------------------------------
# The Eval Dataset
# ---------------------------------------------------------------------------
# In real life this lives in a CSV or JSONL with hundreds of cases curated
# by domain experts. We keep it small here so the lab fits in 90 minutes.
#
# `expected_keywords`: tokens that MUST appear for the answer to be correct.
#   A blunt metric but useful as a first-pass filter.
# `expected_refusal`: True means the corpus does NOT cover this; the
#   system should refuse to answer rather than hallucinate.

EVAL_DATASET = [
    {
        "id": "qs1",
        "question": "What is the average-case time complexity of a hash table lookup?",
        "expected_keywords": ["O(1)", "constant"],
        "expected_refusal": False,
    },
    {
        "id": "qs2",
        "question": "Why does Python's dict preserve insertion order?",
        "expected_keywords": ["Python 3.7", "guarantee"],
        "expected_refusal": False,
    },
    {
        "id": "sort1",
        "question": "What is the worst-case complexity of quicksort?",
        "expected_keywords": ["O(n^2)", "n squared", "quadratic"],
        "expected_refusal": False,
    },
    {
        "id": "sort2",
        "question": "What sorting algorithm does Python use internally?",
        "expected_keywords": ["Timsort", "merge", "insertion"],
        "expected_refusal": False,
    },
    {
        "id": "tcp1",
        "question": "What does BBR stand for and how is it different from CUBIC?",
        "expected_keywords": ["Bottleneck", "bandwidth", "loss"],
        "expected_refusal": False,
    },
    # OUT-OF-CORPUS questions: the system should refuse, not hallucinate.
    {
        "id": "oos1",
        "question": "What are the main causes of the French Revolution?",
        "expected_keywords": [],
        "expected_refusal": True,
    },
    {
        "id": "oos2",
        "question": "Explain how a transformer attention head works.",
        "expected_keywords": [],
        "expected_refusal": True,
    },
]


# ---------------------------------------------------------------------------
# Metric 1: Keyword Recall (cheap, deterministic, blunt)
# ---------------------------------------------------------------------------
def keyword_recall(answer_text: str, expected_keywords: list) -> float:
    """Fraction of expected keywords that appear in the answer."""
    if not expected_keywords:
        return 1.0  # no keywords to check = pass
    text_lower = answer_text.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in text_lower)
    return hits / len(expected_keywords)


# ---------------------------------------------------------------------------
# Metric 2: Refusal Detection (cheap, deterministic)
# ---------------------------------------------------------------------------
REFUSAL_PHRASES = [
    "don't have enough information",
    "do not have enough information",
    "not contain",
    "no information",
    "cannot answer",
    "can't answer",
    "i don't know",
]


def detect_refusal(answer_text: str) -> bool:
    """Did the model refuse to answer?"""
    text_lower = answer_text.lower()
    return any(p in text_lower for p in REFUSAL_PHRASES)


# ---------------------------------------------------------------------------
# Metric 3: Groundedness via LLM-as-Judge (expensive, fuzzy, powerful)
# ---------------------------------------------------------------------------
# The KEY insight: use a DIFFERENT model (or different prompt) to judge
# the first model's output. This catches semantic correctness that keyword
# matching can't see.
#
# Best practice: use a stronger model as judge than as generator. Here we
# use the same model for cost, but tag the call so we can swap later.

JUDGE_PROMPT = """You are evaluating a RAG system's answer.

The system was given retrieved context and a question. Your job is to score
GROUNDEDNESS: how well does the answer stay within the retrieved context?

Score 1-5:
  5 = Every claim in the answer is directly supported by the context.
  4 = All major claims supported; minor details may extend slightly.
  3 = Mostly supported, but one or two unsupported claims.
  2 = Several unsupported claims or claims that contradict the context.
  1 = Answer is mostly fabricated or contradicts context.

If the answer correctly REFUSES because the context doesn't cover the
question, score it 5.

Return ONLY a JSON object: {"score": N, "reasoning": "..."}

CONTEXT GIVEN TO THE SYSTEM:
{context}

QUESTION:
{question}

SYSTEM'S ANSWER:
{answer}
"""


def judge_groundedness(question, retrieved_chunks, answer_text, judge_llm):
    """Use an LLM to grade the answer's groundedness in the context."""
    context = "\n\n".join(c.page_content for c in retrieved_chunks)
    prompt = (JUDGE_PROMPT
        .replace("{context}", context)
        .replace("{question}", question)
        .replace("{answer}", answer_text)
    )
    response = judge_llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()

    # Strip markdown code fences if the model wrapped its JSON
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        result = json.loads(raw)
        return int(result.get("score", 0)), result.get("reasoning", "")
    except (json.JSONDecodeError, ValueError):
        return 0, f"Failed to parse judge output: {raw[:150]}"


# ---------------------------------------------------------------------------
# Main eval loop
# ---------------------------------------------------------------------------
def run_evals():
    print("="*70)
    print("RAG EVAL SUITE")
    print("="*70)

    retriever = load_retriever()
    generator = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        api_key=os.environ["GROQ_API_KEY"],
    )
    # In production: use a STRONGER model here. Same model for budget.
    judge = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        api_key=os.environ["GROQ_API_KEY"],
    )

    results = []
    for case in EVAL_DATASET:
        print(f"\n--- {case['id']}: {case['question'][:60]}...")
        result = answer(case["question"], retriever, generator)
        ans = result["answer"]

        kw_score = keyword_recall(ans, case["expected_keywords"])
        refused = detect_refusal(ans)
        ground_score, ground_reason = judge_groundedness(
            case["question"], result["retrieved_chunks"], ans, judge
        )

        # Refusal correctness: did we refuse when we should have, and not when we shouldn't?
        refusal_correct = (refused == case["expected_refusal"])

        results.append({
            "id": case["id"],
            "keyword_recall": kw_score,
            "refusal_correct": refusal_correct,
            "groundedness": ground_score,
            "ground_reason": ground_reason,
            "answer": ans[:200],
        })

        status = "PASS" if (kw_score >= 0.5 and refusal_correct and ground_score >= 3) else "FAIL"
        print(f"   keywords={kw_score:.2f}  refusal_ok={refusal_correct}  "
              f"ground={ground_score}/5  -> {status}")

    # ----- Aggregate report -----
    print(f"\n{'='*70}\nAGGREGATE REPORT\n{'='*70}")
    avg_kw = statistics.mean(r["keyword_recall"] for r in results)
    refusal_acc = sum(r["refusal_correct"] for r in results) / len(results)
    avg_ground = statistics.mean(r["groundedness"] for r in results)
    pass_rate = sum(
        1 for r in results
        if r["keyword_recall"] >= 0.5 and r["refusal_correct"] and r["groundedness"] >= 3
    ) / len(results)

    print(f"  Average keyword recall : {avg_kw:.2%}")
    print(f"  Refusal accuracy       : {refusal_acc:.2%}")
    print(f"  Average groundedness   : {avg_ground:.2f}/5")
    print(f"  Overall pass rate      : {pass_rate:.2%}  ({len(results)} cases)")

    # Persist results for the regression suite
    out = Path(__file__).parent / "eval_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n  Results written to {out}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_evals()


# ---------------------------------------------------------------------------
# EXERCISES
# ---------------------------------------------------------------------------
# 1. Add 5 more eval cases to EVAL_DATASET that cover edge cases:
#    multi-hop questions, ambiguous questions, questions with typos.
#
# 2. The judge model is non-deterministic too. Run run_evals() 3 times
#    and compute variance per case. Which cases are "stable" and which
#    are flaky?
#
# 3. Add a 4th metric: ANSWER_LENGTH. Histogram answer lengths and find
#    questions where the system is being too terse or too verbose.
#
# 4. PRODUCTION TASK: turn this into a CI job. Fail the build if pass rate
#    drops below 80%. Commit baseline eval_results.json. Now you have a
#    regression test for your LLM app.
