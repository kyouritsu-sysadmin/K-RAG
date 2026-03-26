import json
import logging
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

from endpoints import claude_chat_completion
from agent.prompts import QUERY_REFORMULATOR_SYSTEM, QUERY_REFORMULATOR_USER
from agent.nodes.quadrails import query_guardrail
from tracing import get_langfuse, observe

logger = logging.getLogger(__name__)


# ── Pydantic models (Pydantic v2 API) ─────────────────────────────────────────

class SearchFilters(BaseModel):
    """Structured metadata filters extracted from the user query."""
    year: Optional[int] = Field(None, description="Specific year, e.g. 2024")
    month: Optional[int] = Field(None, description="Month as integer 1–12")
    department: Optional[str] = Field(None, description="Normalised department name")

    @field_validator("month")
    @classmethod
    def validate_month(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and not (1 <= v <= 12):
            raise ValueError("Month must be between 1 and 12")
        return v


class ReformulatedResponse(BaseModel):
    """Structured output expected from the query-reformulation LLM."""
    queries: List[str] = Field(
        ...,
        min_length=1,
        description="Search-optimised variants of the user query.",
    )
    filters: Optional[SearchFilters] = None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_json(text: str) -> str:
    """Strips Markdown code fences and returns the raw JSON string."""
    import re
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    return match.group(1) if match else text.strip()


# ── Node ──────────────────────────────────────────────────────────────────────

@observe(name="query_reformulator", as_type="chain")
def reformulate_query(state: dict) -> dict:
    """
    LangGraph node: raw_query → refined_queries + metadata_filters.

    1. Runs the input-sanitiser guardrail before any LLM call.
    2. Calls Claude to generate 3 search variants + structured filters.
    3. Falls back to the sanitised raw query on any LLM or parse failure.
    """
    lf = get_langfuse()
    raw_query: str = state.get("raw_query", "")

    if lf:
        lf.update_current_span(input={"raw_query": raw_query})

    # ── Guardrail ─────────────────────────────────────────────────────────────
    try:
        safe_query: str = query_guardrail.invoke(raw_query)
    except ValueError as exc:
        logger.warning("Input guardrail blocked query: %s", exc)
        if lf:
            lf.update_current_span(
                output={"blocked": True},
                level="WARNING",
                status_message="input_blocked",
            )
        return {
            "refined_queries": [],
            "metadata_filters": None,
            "error_message": str(exc),
        }

    # ── LLM call + parse ──────────────────────────────────────────────────────
    refined_queries: list
    metadata_filters: dict | None
    try:
        response = claude_chat_completion(
            messages=[
                {"role": "system", "content": QUERY_REFORMULATOR_SYSTEM},
                {"role": "user", "content": QUERY_REFORMULATOR_USER.format(raw_query=safe_query)},
            ],
            temperature=0.1,
        )
        content: str = response["message"]["content"]
        clean_content = _extract_json(content)
        parsed = ReformulatedResponse.model_validate_json(clean_content)
        refined_queries = parsed.queries
        metadata_filters = (
            parsed.filters.model_dump(exclude_none=True)
            if parsed.filters
            else None
        )

    except (json.JSONDecodeError, ValidationError) as exc:
        logger.warning(
            "LLM response parse/validation failed (%s); falling back to raw query.",
            type(exc).__name__,
        )
        refined_queries = [safe_query]
        metadata_filters = None

    except Exception:
        logger.error(
            "Unexpected reformulation error; falling back to raw query.",
            exc_info=True,
        )
        refined_queries = [safe_query]
        metadata_filters = None

    logger.info(
        "Query reformulated: %d variant(s), filters=%s",
        len(refined_queries), metadata_filters,
    )
    if lf:
        lf.update_current_span(
            output={"num_queries": len(refined_queries), "filters": metadata_filters}
        )
    return {
        "refined_queries": refined_queries,
        "metadata_filters": metadata_filters,
    }
