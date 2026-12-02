"""
Streamlit demo UI for the Text-to-SQL Agent (PRD Week 4 / P2).

Run:
  streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from agent import TextToSQLAgent
from config import CONFIG, ConfigValidationError, validate_config

EXAMPLE_QUESTIONS = [
    "How many artists are there?",
    "What are the top 5 best-selling genres by total quantity of tracks sold?",
    "Which 5 albums have the most tracks?",
    "How many distinct tracks appear in the playlist named 'Grunge'?",
    "Which customer spent the most money overall?",
]

st.set_page_config(page_title="Text-to-SQL Agent", page_icon="🗄️", layout="wide")
st.title("Text-to-SQL Agent")
st.caption("Ask natural-language questions against the Chinook SQLite database with schema pruning, AST validation, and self-correction.")

with st.sidebar:
    st.header("Configuration")
    st.markdown(
        f"- **Provider:** `{CONFIG.llm_provider}`\n"
        f"- **Generation Model:** `{CONFIG.generation_model}`\n"
        f"- **Embedding Model:** `{CONFIG.embedding_model}`\n"
        f"- **Row Limit:** `{CONFIG.row_limit}`\n"
        f"- **Timeout:** `{CONFIG.query_timeout_seconds}s`"
    )
    st.divider()
    use_pruning = st.checkbox("Schema Pruning (FR-2)", value=True)
    use_few_shot = st.checkbox("Few-Shot Retrieval (FR-3)", value=True)
    max_retries = st.slider("Max Self-Correction Retries (FR-7)", min_value=0, max_value=5, value=CONFIG.max_retries)

st.subheader("Try an example question")
cols = st.columns(len(EXAMPLE_QUESTIONS))
for idx, ex in enumerate(EXAMPLE_QUESTIONS):
    if cols[idx].button(ex, key=f"ex_{idx}", use_container_width=True):
        st.session_state["question_input"] = ex

question = st.text_input(
    "Ask a question about the database",
    key="question_input",
    placeholder="e.g. Which 5 artists have the most tracks?",
)

if st.button("Run Query", type="primary", disabled=not question.strip()):
    try:
        validate_config(CONFIG, require_credentials=True)
        with st.spinner("Generating and executing SQL..."):
            agent = TextToSQLAgent(
                use_pruning=use_pruning,
                use_few_shot=use_few_shot,
                max_retries=max_retries,
            )
            result = agent.answer(question.strip())
    except ConfigValidationError as e:
        st.error(f"Configuration error: {e}")
    except Exception as e:
        st.error(f"Could not complete request: {e}")
    else:
        if result.success:
            st.success(
                f"Succeeded in {len(result.attempts)} attempt(s) "
                f"({result.total_ms:.0f} ms) — {len(result.rows)} row(s) returned."
            )
        else:
            st.error(f"Query failed after {len(result.attempts)} attempt(s): {result.error or 'Unknown error'}")

        if result.pruning_warnings:
            st.info("Schema pruning notes: " + " | ".join(result.pruning_warnings))

        with st.expander("Generated SQL", expanded=True):
            if result.final_sql:
                st.code(result.final_sql, language="sql")
            else:
                st.write("No SQL generated.")

        if result.success:
            st.subheader("Results")
            if result.rows:
                df = pd.DataFrame(result.rows, columns=result.columns)
                st.dataframe(df, use_container_width=True)
            else:
                st.info("Query executed successfully and returned 0 rows.")

        with st.expander("Retry & Execution Trace"):
            st.markdown(f"**Pruned tables:** `{', '.join(result.pruned_tables)}`")
            for r in result.pruning_reasons:
                st.caption(f"• {r}")
            for att in result.attempts:
                status = "PASS" if (att.execution and att.execution.success) else "FAIL"
                st.markdown(
                    f"**Attempt {att.attempt_number + 1} [{status}]** — "
                    f"gen: `{att.generation_ms:.0f}ms`, val: `{att.validation_ms:.0f}ms`, exec: `{att.execution_ms:.0f}ms`"
                )
                st.code(att.generated_sql, language="sql")
                if not att.validation.is_valid:
                    st.warning("Validation errors: " + "; ".join(att.validation.errors))
                elif att.validation.warnings:
                    st.caption("Validation warnings: " + "; ".join(att.validation.warnings))
                if att.execution and not att.execution.success:
                    st.warning(f"Execution error: {att.execution.error}")
