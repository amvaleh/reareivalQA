"""CLI entrypoint for the Adaptive RAG project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evaluation import ANSWER_MATCHES_PATH, RESULTS_PATH, evaluate_dataset
from rag import adaptive_rag_pipeline


def _print_summary(summary_df) -> None:
    print("\nSummary metrics:")
    print(summary_df.to_string(index=False))


def _print_examples(detailed_df, limit: int = 5) -> None:
    print(f"\nFirst {min(limit, len(detailed_df))} detailed examples:")
    preview_df = detailed_df.head(limit).copy()
    preview_df.insert(1, "row_id", range(1, len(preview_df) + 1))
    columns = [
        "method",
        "row_id",
        "gold_answer",
        "predicted_answer",
        "answer_correct",
        "gold_needs_retrieval",
        "predicted_retrieval_decision",
        "retrieval_decision_correct",
        "retrieved_title",
        "context_tokens",
    ]
    print(preview_df.loc[:, columns].to_string(index=False))


def run_full_evaluation() -> None:
    print("Running benchmark mode over dataset.json...", flush=True)
    summary_df, detailed_df = evaluate_dataset(verbose=True)
    _print_summary(summary_df)
    _print_examples(detailed_df)
    print(f"\nDetailed results saved to: {RESULTS_PATH}")
    print(f"Answer match checks saved to: {ANSWER_MATCHES_PATH}")


def run_single_question(question: str) -> None:
    result = adaptive_rag_pipeline(question)
    print(f"Question: {question}")
    print(f"Retrieval decision: {result['decision']}")
    print(f"Retrieval used: {'yes' if result['decision'] == 'Yes' else 'no'}")
    print(f"Retrieved title: {result['retrieved_title']}")
    print(f"Retrieved body: {result['context']}")
    print(f"Final answer: {result['answer']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adaptive RAG demo using Groq and google retrieval."
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Run a single question instead of the full evaluation.",
    )
    args = parser.parse_args()

    try:
        if args.question:
            run_single_question(args.question)
            return

        run_full_evaluation()
    except (OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
