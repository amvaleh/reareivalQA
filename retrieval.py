"""Simple Tavily retrieval for the Adaptive RAG system."""

from __future__ import annotations

import os
from typing import List

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


def _get_client() -> TavilyClient:
    """Create a Tavily client from the environment."""

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "TAVILY_API_KEY is missing. Set it in your environment or .env file."
        )
    return TavilyClient(api_key=api_key)


def _build_context_from_results(results: List[dict]) -> str:
    """Convert Tavily search results into a compact retrieval context."""

    context_parts: List[str] = []
    for index, result in enumerate(results[:2], start=1):
        title = result.get("title") or ""
        url = result.get("url") or ""
        content = result.get("content") or result.get("raw_content") or ""
        if not content:
            continue

        snippet = " ".join(str(content).split())[:350]
        context_parts.append(f"[{index}] {title}\n{snippet}\nSource: {url}".strip())

    return "\n\n".join(context_parts)[:1800]


def _is_current_or_time_sensitive(question: str) -> bool:
    lowered = question.lower()
    keywords = [
        "today",
        "current",
        "latest",
        "now",
        "this week",
        "this month",
        "price",
        "stock",
        "oil",
        "news",
    ]
    return any(keyword in lowered for keyword in keywords)


def retrieve_web_context(question: str, sentences: int = 5) -> dict:
    """Retrieve a short Tavily-derived web context for a question."""

    try:
        client = _get_client()
        response = client.search(
            question,
            search_depth="basic",
            max_results=3,
            include_raw_content=False,
            include_answer=True,
            include_images=False,
            topic="news" if _is_current_or_time_sensitive(question) else "general",
        )

        results = response.get("results", []) if isinstance(response, dict) else []
        if not results:
            answer = response.get("answer", "") if isinstance(response, dict) else ""
            return {"title": None, "context": answer[:400]}

        title = results[0].get("title")
        answer = response.get("answer", "") if isinstance(response, dict) else ""
        context = _build_context_from_results(results)
        if answer:
            prefix = f"Tavily answer: {answer.strip()}"
            context = f"{prefix}\n\n{context}" if context else prefix
        if not context:
            return {"title": title, "context": ""}

        return {"title": title, "context": context[:1800]}
    except Exception:
        return {"title": None, "context": ""}


def retrieve_wikipedia(question: str, sentences: int = 5) -> dict:
    """Backward-compatible alias for older code paths."""

    return retrieve_web_context(question, sentences=sentences)
