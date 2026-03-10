"""
Groq API wrapper.

Sends clean (guardrail-approved) messages to the Groq API using the
llama-3.1-8b-instant model. Includes retry/fallback logic.
"""

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

_client = None
MODEL = "llama-3.1-8b-instant"
FALLBACK_RESPONSE = (
    "I'm sorry, but I'm temporarily unable to process your request. "
    "Please try again in a moment."
)


def _get_client():
    """Lazily create the Groq client."""
    global _client
    if _client is None:
        from groq import Groq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Get a free key at https://console.groq.com"
            )
        _client = Groq(api_key=api_key)
    return _client


def chat(
    user_message: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> tuple[str, str]:
    """
    Send a message to Groq and return (response_text, model_name).

    Falls back to a static message if the API call fails for any reason.
    """
    if system_prompt is None:
        system_prompt = (
            "You are a helpful, harmless, and honest assistant. "
            "Answer the user's question concisely."
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    try:
        client = _get_client()
        completion = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = completion.choices[0].message.content or ""
        return text.strip(), MODEL
    except Exception as exc:
        # Log the error but don't crash — return fallback
        import traceback
        traceback.print_exc()
        return FALLBACK_RESPONSE, f"{MODEL} (fallback: {type(exc).__name__})"
