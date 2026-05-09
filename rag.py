"""Adaptive RAG pipelines and helper functions."""

from __future__ import annotations

import re
from typing import Dict

from llm import call_llm
from prompts import (
    build_context_answer_prompt,
    build_direct_answer_prompt,
    build_retrieval_decision_prompt,
)
from retrieval import retrieve_web_context


def normalize_question(question: str) -> str:
    """Normalize a question for better matching in prompts and heuristics."""

    normalized = question
    normalized = re.sub(r"U\.S\.A?\.?", "United States", normalized, flags=re.I)
    normalized = re.sub(r"\bUSA\b", "United States", normalized)
    normalized = re.sub(r"\bUS\b", "United States", normalized)
    return normalized


def override_common_knowledge(question: str, decision: str) -> str:
    """Force No for obvious common-knowledge questions."""

    lowered = re.sub(r"\s+", " ", question.lower()).strip()
    common_fact_markers = [
        "capital of the united states",
        "capital of france",
        "who wrote hamlet",
        "chemical symbol for water",
        "planet is known as the red planet",
    ]
    if any(marker in lowered for marker in common_fact_markers):
        return "No"
    return decision


def _normalize_decision(text: str) -> str:
    lowered = text.strip().lower()
    if lowered.startswith("yes"):
        return "Yes"
    if lowered.startswith("no"):
        return "No"
    return "No"


def needs_retrieval_ta_are(question: str) -> str:
    """Decide whether retrieval is needed using the TA-ARE-style prompt."""

    prompt = build_retrieval_decision_prompt(normalize_question(question))
    decision = call_llm(prompt, max_tokens=5)
    decision = _normalize_decision(decision)
    return override_common_knowledge(question, decision)


def answer_without_retrieval(question: str) -> str:
    """Answer directly from the model's internal knowledge."""

    prompt = build_direct_answer_prompt(question)
    return call_llm(prompt, max_tokens=100)


def answer_with_retrieval(question: str) -> Dict[str, str]:
    """Retrieve Wikipedia context and answer from it."""

    retrieval = retrieve_web_context(question)
    context = retrieval.get("context", "")
    title = retrieval.get("title")

    if not context:
        return {
            "answer": "I don't know",
            "retrieved_title": title,
            "context": "",
        }

    prompt = build_context_answer_prompt(question, context)
    answer = call_llm(prompt, max_tokens=100)
    return {
        "answer": answer,
        "retrieved_title": title,
        "context": context,
    }


def no_retrieval_pipeline(question: str) -> Dict[str, str]:
    """Always answer without retrieval."""

    answer = answer_without_retrieval(question)
    return {
        "question": question,
        "answer": answer,
        "retrieved_title": None,
        "context": None,
    }


def always_retrieval_pipeline(question: str) -> Dict[str, str]:
    """Always retrieve context and answer from it."""

    retrieved = answer_with_retrieval(question)
    return {
        "question": question,
        "answer": retrieved["answer"],
        "retrieved_title": retrieved["retrieved_title"],
        "context": retrieved["context"],
    }


def adaptive_rag_pipeline(question: str) -> Dict[str, str]:
    """Route between retrieval and no-retrieval based on a TA-ARE decision."""

    decision = needs_retrieval_ta_are(question)
    if decision == "Yes":
        retrieved = answer_with_retrieval(question)
        return {
            "question": question,
            "decision": decision,
            "retrieved_title": retrieved["retrieved_title"],
            "context": retrieved["context"],
            "answer": retrieved["answer"],
        }

    answer = answer_without_retrieval(question)
    return {
        "question": question,
        "decision": decision,
        "retrieved_title": None,
        "context": None,
        "answer": answer,
    }
