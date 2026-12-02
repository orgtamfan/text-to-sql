"""
FR-4: SQL generation (+ the re-prompt path used by agent.py for FR-7
self-correction).

Sends pruned schema + few-shot examples + question to the LLM and returns a
single SQL statement. Kept deliberately dumb: this module has no retry logic
or validation of its own -- that's agent.py's job (FR-7) and validator.py's
job (FR-5), respectively.
"""
from __future__ import annotations

import re

from llm_client import LLMResponse, chat_complete, chat_complete_detailed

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


def _build_initial_prompt(question: str, schema_prompt: str, few_shot_block: str = "") -> str:
    user_parts = [f"Schema:\n{schema_prompt}"]
    if few_shot_block:
        user_parts.append(f"Examples:\n{few_shot_block}")
    user_parts.append(f"Question: {question}\n\nSQL:")
    return "\n\n".join(user_parts)


def _build_retry_prompt(
    question: str,
    schema_prompt: str,
    previous_sql: str,
    error_message: str,
    few_shot_block: str = "",
) -> str:
    user_parts = [f"Schema:\n{schema_prompt}"]
    if few_shot_block:
        user_parts.append(f"Examples:\n{few_shot_block}")
    user_parts.append(
        f"Question: {question}\n\n"
        f"Your previous SQL attempt failed:\n{previous_sql}\n\n"
        f"Error:\n{error_message}\n\n"
        f"Write a corrected SELECT statement that fixes this error. SQL:"
    )
    return "\n\n".join(user_parts)


def generate_sql_detailed(
    question: str,
    schema_prompt: str,
    few_shot_block: str = "",
) -> tuple[str, LLMResponse]:
    user_prompt = _build_initial_prompt(question, schema_prompt, few_shot_block)
    resp = chat_complete_detailed(_SYSTEM_PROMPT, user_prompt)
    return _strip_code_fences(resp.text), resp


def regenerate_sql_with_error_detailed(
    question: str,
    schema_prompt: str,
    previous_sql: str,
    error_message: str,
    few_shot_block: str = "",
) -> tuple[str, LLMResponse]:
    user_prompt = _build_retry_prompt(
        question, schema_prompt, previous_sql, error_message, few_shot_block
    )
    resp = chat_complete_detailed(_SYSTEM_PROMPT, user_prompt)
    return _strip_code_fences(resp.text), resp


def generate_sql(question: str, schema_prompt: str, few_shot_block: str = "") -> str:
    """FR-4: first-pass generation."""
    user_prompt = _build_initial_prompt(question, schema_prompt, few_shot_block)
    raw = chat_complete(_SYSTEM_PROMPT, user_prompt)
    return _strip_code_fences(raw)


def regenerate_sql_with_error(
    question: str,
    schema_prompt: str,
    previous_sql: str,
    error_message: str,
    few_shot_block: str = "",
) -> str:
    """FR-7: self-correction re-prompt."""
    user_prompt = _build_retry_prompt(
        question, schema_prompt, previous_sql, error_message, few_shot_block
    )
    raw = chat_complete(_SYSTEM_PROMPT, user_prompt)
    return _strip_code_fences(raw)
