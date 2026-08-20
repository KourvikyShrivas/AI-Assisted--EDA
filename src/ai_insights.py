"""
src/ai_insights.py

Wraps the Groq API to turn small, pre-computed "findings" dictionaries into
concise business insights. The full dataset is NEVER sent to the model -
only summary statistics that have already been calculated in analysis.py.

The Groq API key is read exclusively from st.secrets["GROQ_API_KEY"].
If it is missing, or if the API call fails for any reason, this module
returns a friendly fallback message instead of raising - the app must keep
working without AI insights.
"""

from __future__ import annotations

import json

import streamlit as st

MODEL_NAME = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "You are a senior data analyst assistant embedded in an exploratory "
    "data analysis dashboard. You are given ONLY pre-computed summary "
    "statistics for one section of the analysis (never raw data). "
    "Write a concise business interpretation in 3-4 sentences that covers, "
    "in a natural flow (no headers or bullet points):\n"
    "1) what the data shows,\n"
    "2) what it means for the business,\n"
    "3) what should be investigated further,\n"
    "4) one concrete recommendation.\n"
    "Be specific, reference the actual numbers you were given, and never "
    "invent facts that are not present in the provided statistics."
)


@st.cache_resource(show_spinner=False)
def _get_client():
    """
    Build and cache a Groq client. Returns None if the API key is not
    configured, so callers can degrade gracefully.
    """
    api_key = st.secrets.get("GROQ_API_KEY", None)
    if not api_key:
        return None

    try:
        from groq import Groq
    except ImportError:
        return None

    try:
        return Groq(api_key=api_key)
    except Exception:
        return None


def is_ai_available() -> bool:
    """Cheap check used by the UI to decide whether to show AI controls."""
    return _get_client() is not None


def _serialize_findings(findings: dict) -> str:
    """Convert a findings dict (which may hold numpy/pandas scalars) to
    clean JSON text safe to send to the model."""

    def default(o):
        try:
            return float(o)
        except (TypeError, ValueError):
            return str(o)

    return json.dumps(findings, indent=2, default=default)


def generate_ai_insight(step_name: str, findings: dict) -> str:
    """
    Generate a concise AI business insight for one analysis section.

    Parameters
    ----------
    step_name: str
        Human-readable name of the analysis section (e.g. "Missing Value Analysis").
    findings: dict
        Small dictionary of already-computed statistics. Must be JSON-serializable
        (or contain numpy/pandas scalars, which are coerced to floats/strings).

    Returns
    -------
    str
        A 3-4 sentence business interpretation, or a friendly explanatory
        message if AI insights are unavailable / the call failed.
    """
    if not findings:
        return "Not enough computed data was available to generate an insight for this section."

    client = _get_client()
    if client is None:
        return (
            "AI insights are unavailable because no Groq API key is configured. "
            "Add GROQ_API_KEY to your Streamlit secrets to enable this feature."
        )

    findings_text = _serialize_findings(findings)
    user_prompt = (
        f"Analysis section: {step_name}\n\n"
        f"Computed findings (JSON):\n{findings_text}\n\n"
        "Write the 3-4 sentence business interpretation now."
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
            max_tokens=300,
        )
        content = response.choices[0].message.content
        return content.strip() if content else "The AI model returned an empty response."

    except Exception as exc:  # noqa: BLE001 - we deliberately want a catch-all here
        return f"AI insight could not be generated right now ({type(exc).__name__}). Please try again later."