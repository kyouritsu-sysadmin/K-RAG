"""
Node 5: Analysis Agent

Generates a grounded, cited answer from assembled parent documents.
"""
import logging

import ollama

from config import LLM_MODEL
from agent.prompts import ANALYST_SYSTEM, ANALYST_USER, NO_RESULTS_RESPONSE

logger = logging.getLogger(__name__)


def _build_context_string(parent_documents: list) -> str:
    """Formats parent documents into a delimited context string for the LLM."""
    if not parent_documents:
        return ""

    sections = []
    for i, doc in enumerate(parent_documents, 1):
        meta = doc.metadata
        file_name = meta.get("file_name", "不明")
        header = meta.get("header_2", meta.get("header_1", ""))
        folder = meta.get("folder_directory", "")

        header_line = f"### 文書 {i}: {file_name}"
        if header:
            header_line += f" — セクション: {header}"
        if folder:
            header_line += f" ({folder})"

        sections.append(f"{header_line}\n\n{doc.page_content}")

    return "\n\n---\n\n".join(sections)


def _extract_citations(parent_documents: list) -> list:
    """Extracts deduplicated source references from parent document metadata."""
    citations = []
    seen = set()
    for doc in parent_documents:
        file_name = doc.metadata.get("file_name", "不明")
        header = doc.metadata.get("header_2", "")

        cite_key = f"{file_name}:{header}"
        if cite_key not in seen:
            seen.add(cite_key)
            citation = file_name
            if header:
                citation += f" — {header}"
            citations.append(citation)

    return citations


def analyze(state: dict) -> dict:
    """LangGraph node: raw_query + parent_documents -> final_answer + citations."""
    raw_query = state["raw_query"]
    parent_documents = state.get("parent_documents", [])

    if not parent_documents:
        logger.warning("No parent documents available for analysis.")
        return {"final_answer": NO_RESULTS_RESPONSE, "citations": []}

    context = _build_context_string(parent_documents)

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": ANALYST_SYSTEM},
            {"role": "user", "content": ANALYST_USER.format(context=context, raw_query=raw_query)},
        ],
        options={"temperature": 0.1},
    )

    final_answer = response["message"]["content"]
    citations = _extract_citations(parent_documents)

    logger.info("Analysis complete. Answer: %d chars, Citations: %d source(s)",
                len(final_answer), len(citations))

    return {"final_answer": final_answer, "citations": citations}
