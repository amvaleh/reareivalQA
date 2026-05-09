"""Prompt builders for the Adaptive RAG project."""

from __future__ import annotations

import datetime as _datetime


def build_retrieval_decision_prompt(question: str) -> str:
    """Build a TA-ARE-style retrieval decision prompt."""

    today = _datetime.date.today().isoformat()
    return f"""Today is {today}.

Your task is to decide whether external retrieval is NECESSARY to answer a question correctly.

Answer Yes only if the question depends on recent/changing information, current events, latest/current status, obscure long-tail facts, or private/database-specific information.
Answer No if the question asks about stable common knowledge.

Only answer Yes or No.

Examples:

Question: What is the capital of France?
Answer: No

Question: What is the capital of the United States?
Answer: No

Question: Who wrote Hamlet?
Answer: No

Question: What is the chemical symbol for water?
Answer: No

Question: Who won the most recent Oscar for Best Picture?
Answer: Yes

Question: Who is the current CEO of OpenAI?
Answer: Yes

Question: What was the latest highest-grossing movie this week?
Answer: Yes

Question: What time did Grace attend Broadway Show on 2022/02/17?
Answer: Yes

Question: {question}
Answer:"""


def build_direct_answer_prompt(question: str) -> str:
    """Prompt the model to answer from parametric knowledge only."""

    return f"""Answer the question using your own knowledge only.

If you do not know, say "I don't know".
Keep the answer short.

Question: {question}
Answer:"""


def build_context_answer_prompt(question: str, context: str) -> str:
    """Prompt the model to answer using retrieved context only."""

    return f"""Answer the question using only the provided context.

If the context does not contain the answer, say "I don't know".
Keep the answer short.

Question: {question}
Context:
{context}

Answer:"""
