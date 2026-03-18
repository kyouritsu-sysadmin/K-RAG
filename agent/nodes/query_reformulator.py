"""
Node 1: Query Reformulator

Transforms a raw user question into a vector-search-optimized query
and extracts structured metadata filters.
"""
import re
import json
import logging

import ollama

from config import LLM_MODEL
from agent.prompts import QUERY_REFORMULATOR_SYSTEM, QUERY_REFORMULATOR_USER

logger = logging.getLogger(__name__)


def _parse_llm_json(text: str) -> dict:
    """Extracts JSON from LLM output, handling code blocks and extra text."""
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    return {}


def _clean_filters(raw_filters: dict) -> dict | None:
    """Normalizes extracted filters. Returns None if no valid filters found."""
    cleaned = {}

    year = raw_filters.get("year")
    if year is not None:
        try:
            cleaned["year"] = int(year)
        except (ValueError, TypeError):
            pass

    month = raw_filters.get("month")
    if month is not None:
        try:
            cleaned["month"] = int(month)
        except (ValueError, TypeError):
            pass

    department = raw_filters.get("department")
    if department and isinstance(department, str) and department.strip():
        cleaned["department"] = department.strip()

    return cleaned if cleaned else None


def reformulate_query(state: dict) -> dict:
    """LangGraph node: raw_query -> refined_query + metadata_filters."""
    raw_query = state["raw_query"]

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": QUERY_REFORMULATOR_SYSTEM},
            {"role": "user", "content": QUERY_REFORMULATOR_USER.format(raw_query=raw_query)},
        ],
        options={"temperature": 0.0},
    )

    parsed = _parse_llm_json(response["message"]["content"])

    refined_query = parsed.get("query", raw_query)
    if not refined_query or not refined_query.strip():
        refined_query = raw_query

    raw_filters = parsed.get("filters", {})
    metadata_filters = _clean_filters(raw_filters) if raw_filters else None

    logger.info("Query reformulated: '%s' -> '%s' | filters=%s", raw_query, refined_query, metadata_filters)

    return {
        "refined_query": refined_query,
        "metadata_filters": metadata_filters,
    }
