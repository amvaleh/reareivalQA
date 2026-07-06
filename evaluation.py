"""Evaluation helpers for the Adaptive RAG project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd

from llm import call_llm
from rag import adaptive_rag_pipeline, always_retrieval_pipeline, no_retrieval_pipeline

try:  # pragma: no cover - optional dependency path
    import tiktoken
except Exception:  # pragma: no cover - fallback when tokenizer is unavailable
    tiktoken = None

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset.json"
RESULTS_PATH = PROJECT_ROOT / "results.csv"
ANSWER_MATCHES_PATH = PROJECT_ROOT / "answer_matches.csv"

_TOKENIZER = None


def load_dataset(path: Path = DATASET_PATH) -> List[dict]:
    """Load the evaluation dataset."""

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def answer_matches(
    gold_answer: str,
    predicted_answer: str,
    match_log: List[dict] | None = None,
) -> bool:
    """Use Groq to judge whether two answers are semantically equivalent."""

    if not gold_answer or not predicted_answer:
        if match_log is not None:
            match_log.append(
                {
                    "gold_answer": gold_answer,
                    "predicted_answer": predicted_answer,
                    "llm_compare_is_matched": False,
                    "llm_raw_response": "",
                }
            )
        return False

    prompt = f"""You are evaluating short-answer question answering.

Decide whether the predicted answer is semantically equivalent to the gold answer.
Accept minor wording differences, abbreviations, and extra explanatory text if the core answer matches.
Return only True or False.

Gold answer: {gold_answer}
Predicted answer: {predicted_answer}

Equivalent:"""
    raw_decision = call_llm(prompt, max_tokens=5).strip()
    is_matched = raw_decision.lower().startswith("true")
    if match_log is not None:
        match_log.append(
            {
                "gold_answer": gold_answer,
                "predicted_answer": predicted_answer,
                "llm_compare_is_matched": is_matched,
                "llm_raw_response": raw_decision,
            }
        )
    return is_matched


def count_context_tokens(text: str | None) -> int:
    """Estimate token count for retrieved context."""

    if not text:
        return 0

    global _TOKENIZER
    if tiktoken is not None:
        if _TOKENIZER is None:
            try:
                _TOKENIZER = tiktoken.get_encoding("cl100k_base")
            except Exception:
                _TOKENIZER = None
        if _TOKENIZER is not None:
            return len(_TOKENIZER.encode(text))

    return len(text.split())


def _run_one_method(method: str, question: str) -> dict:
    if method == "no_retrieval":
        result = no_retrieval_pipeline(question)
        return {
            "answer": result["answer"],
            "retrieval_decision": None,
            "retrieved_title": None,
            "context": None,
            "context_tokens": 0,
        }
    if method == "always_retrieval":
        result = always_retrieval_pipeline(question)
        return {
            "answer": result["answer"],
            "retrieval_decision": None,
            "retrieved_title": result["retrieved_title"],
            "context": result["context"],
            "context_tokens": count_context_tokens(result["context"]),
        }

    result = adaptive_rag_pipeline(question)
    return {
        "answer": result["answer"],
        "retrieval_decision": result["decision"],
        "retrieved_title": result["retrieved_title"],
        "context": result["context"],
        "context_tokens": count_context_tokens(result["context"]),
    }


def evaluate_dataset(
    path: Path = DATASET_PATH, verbose: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all three pipelines on the dataset."""

    dataset = load_dataset(path)
    methods = ["no_retrieval", "always_retrieval", "adaptive_rag"]
    detailed_rows = []
    match_log = []
    summary_rows = []

    for method in methods:
        if verbose:
            print(
                f"\n[{method}] starting {len(dataset)} questions",
                flush=True,
            )
        method_rows = []
        for index, item in enumerate(dataset, start=1):
            question = item["question"]
            gold_answer = item["gold_answer"]
            gold_needs = item["needs_retrieval"]

            if verbose:
                print(
                    f"[{method}] ({index}/{len(dataset)}) {question}",
                    flush=True,
                )

            result = _run_one_method(method, question)
            answer_correct = answer_matches(gold_answer, result["answer"], match_log)
            retrieval_correct = None
            if method == "adaptive_rag":
                retrieval_correct = result["retrieval_decision"] == gold_needs

            row = {
                "method": method,
                "question": question,
                "gold_answer": gold_answer,
                "predicted_answer": result["answer"],
                "answer_correct": answer_correct,
                "gold_needs_retrieval": gold_needs,
                "predicted_retrieval_decision": result["retrieval_decision"],
                "retrieval_decision_correct": retrieval_correct,
                "retrieved_title": result["retrieved_title"],
                "context": result["context"],
                "context_tokens": result["context_tokens"],
            }
            detailed_rows.append(row)
            method_rows.append(row)

        answer_accuracy = sum(r["answer_correct"] for r in method_rows) / len(method_rows)
        avg_context_tokens = sum(r["context_tokens"] for r in method_rows) / len(method_rows)
        summary_rows.append(
            {
                "method": method,
                "answer_accuracy": answer_accuracy,
                "avg_context_tokens": avg_context_tokens,
                "retrieval_decision_accuracy": (
                    sum(
                        r["retrieval_decision_correct"] is True for r in method_rows
                    )
                    / len(method_rows)
                    if method == "adaptive_rag"
                    else None
                ),
            }
        )

        if verbose:
            print(
                (
                    f"[{method}] done. "
                    f"answer_accuracy={answer_accuracy:.3f}, "
                    f"avg_context_tokens={avg_context_tokens:.1f}"
                ),
                flush=True,
            )

    detailed_df = pd.DataFrame(detailed_rows)
    summary_df = pd.DataFrame(summary_rows)
    answer_matches_df = pd.DataFrame(match_log)
    detailed_df.to_csv(RESULTS_PATH, index=False)
    answer_matches_df.to_csv(ANSWER_MATCHES_PATH, index=False)
    return summary_df, detailed_df


if __name__ == "__main__":  # pragma: no cover
    summary, detailed = evaluate_dataset(verbose=True)
    print(summary.to_string(index=False))
