"""
FR-4: SQL generation (+ the re-prompt path used by agent.py for FR-7
self-correction).

Sends pruned schema + few-shot examples + question to the LLM and returns a
single SQL statement. Kept deliberately dumb: this module has no retry logic
or validation of its own -- that's agent.py's job (FR-7) and validator.py's
job (FR-5), respectively. generator.py's only responsibility is prompt
construction and response parsing.
"""
from __future__ import annotations

import re

from llm_client import chat_complete

_SYSTEM_PROMPT = """You are an expert SQL analyst. Given a database schema and a \
question, write a single SQLite SELECT statement that answers the question.

Rules:
- Output ONLY the SQL statement, no explanation, no markdown code fences.
- Use only tables and columns that appear in the schema below.
- Never use INSERT, UPDATE, DELETE, DROP, ALTER, or any statement other than SELECT.
- Prefer explicit column names over SELECT * when the question asks for specific fields.
"""


def _strip_code_fences(text: str) -> str:
    """Models love wrapping SQL in ```sql ... ``` even when told not to."""
    text = text.strip()
    fence_match = re.match(r"^```(?:sql)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def generate_sql(question: str, schema_prompt: str, few_shot_block: str = "") -> str:
    """FR-4: first-pass generation."""
    user_parts = [f"Schema:\n{schema_prompt}"]
    if few_shot_block:
        user_parts.append(f"Examples:\n{few_shot_block}")
    user_parts.append(f"Question: {question}\n\nSQL:")
    user_prompt = "\n\n".join(user_parts)

    raw = chat_complete(_SYSTEM_PROMPT, user_prompt)
    return _strip_code_fences(raw)


def regenerate_sql_with_error(
    question: str,
    schema_prompt: str,
    previous_sql: str,
    error_message: str,
    few_shot_block: str = "",
) -> str:
    """FR-7: self-correction re-prompt. Includes the failed SQL and the exact
    error (from validator.py or executor.py) so the model can target the fix
    rather than regenerating blind."""
    user_parts = [f"Schema:\n{schema_prompt}"]
    if few_shot_block:
        user_parts.append(f"Examples:\n{few_shot_block}")
    user_parts.append(
        f"Question: {question}\n\n"
        f"Your previous SQL attempt failed:\n{previous_sql}\n\n"
        f"Error:\n{error_message}\n\n"
        f"Write a corrected SELECT statement that fixes this error. SQL:"
    )
    user_prompt = "\n\n".join(user_parts)

    raw = chat_complete(_SYSTEM_PROMPT, user_prompt)
    return _strip_code_fences(raw)
