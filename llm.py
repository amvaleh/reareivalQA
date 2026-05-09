"""Groq LLM wrapper used by the Adaptive RAG pipelines."""

from __future__ import annotations

import os
import time
from typing import Optional

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL_NAME = "llama-3.1-8b-instant"


def _get_client() -> Groq:
    """Create a Groq client from the environment."""

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Set it in your environment or .env file."
        )
    return Groq(api_key=api_key)


def call_llm(prompt: str, max_tokens: int = 100, retries: int = 3) -> str:
    """Call Groq chat completions with light retry handling."""

    client = _get_client()
    last_error: Optional[Exception] = None

    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:  # pragma: no cover - defensive retry path
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2**attempt)

    raise RuntimeError(f"Groq request failed after {retries} attempts: {last_error}")
