"""Evaluation helpers for the Adaptive RAG project."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

from rag import adaptive_rag_pipeline, always_retrieval_pipeline, no_retrieval_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset.json"
RESULTS_PATH = PROJECT_ROOT / "results.csv"


def load_dataset(path: Path = DATASET_PATH) -> List[dict]:
    """Load the evaluation dataset."""

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("washington, d.c.", "washington")
    text = text.replace("washington dc", "washington")
    text = text.replace("william shakespeare", "shakespeare")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def answer_matches(gold_answer: str, predicted_answer: str) -> bool:
    """Check answer match with light alias handling."""

    gold = _normalize_text(gold_answer)
    predicted = _normalize_text(predicted_answer)

    if not gold or not predicted:
        return False

    aliases = {
        "washington d c": ["washington", "washington dc", "washington d c"],
        "william shakespeare": ["shakespeare", "william shakespeare"],
        "h2o": ["h2o", "water"],
        "paris": ["paris"],
        "mars": ["mars"],
        "sam altman": ["sam altman", "altman"],
        "anora": ["anora"],
        "han kang": ["han kang"],
        "javier milei": ["javier milei", "milei"],
        "iphone 16 or current answer may vary": ["iphone 16", "current iphone", "iphone"],
        "8 00 pm": ["8 00 pm", "8 pm", "8:00 pm"],
    }

    if gold in aliases:
        return any(alias in predicted for alias in aliases[gold])

    if gold in predicted:
        return True

    return predicted in gold


def _run_one_method(method: str, question: str) -> dict:
    if method == "no_retrieval":
        result = no_retrieval_pipeline(question)
        return {
            "answer": result["answer"],
            "retrieval_decision": None,
            "retrieved_title": None,
            "context": None,
        }
    if method == "always_retrieval":
        result = always_retrieval_pipeline(question)
        return {
            "answer": result["answer"],
            "retrieval_decision": None,
            "retrieved_title": result["retrieved_title"],
            "context": result["context"],
        }

    result = adaptive_rag_pipeline(question)
    return {
        "answer": result["answer"],
        "retrieval_decision": result["decision"],
        "retrieved_title": result["retrieved_title"],
        "context": result["context"],
    }


def evaluate_dataset(
    path: Path = DATASET_PATH, verbose: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all three pipelines on the dataset."""

    dataset = load_dataset(path)
    methods = ["no_retrieval", "always_retrieval", "adaptive_rag"]
    detailed_rows = []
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
            answer_correct = answer_matches(gold_answer, result["answer"])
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
            }
            detailed_rows.append(row)
            method_rows.append(row)

        answer_accuracy = sum(r["answer_correct"] for r in method_rows) / len(method_rows)
        summary_rows.append(
            {
                "method": method,
                "answer_accuracy": answer_accuracy,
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
                f"[{method}] done. answer_accuracy={answer_accuracy:.3f}",
                flush=True,
            )

    detailed_df = pd.DataFrame(detailed_rows)
    summary_df = pd.DataFrame(summary_rows)
    detailed_df.to_csv(RESULTS_PATH, index=False)
    return summary_df, detailed_df


if __name__ == "__main__":  # pragma: no cover
    summary, detailed = evaluate_dataset(verbose=True)
    print(summary.to_string(index=False))
