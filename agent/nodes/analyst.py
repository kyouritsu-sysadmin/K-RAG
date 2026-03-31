import json
import logging
from pathlib import Path

from endpoints import hf_chat_completion, claude_chat_completion
from agent.prompts import ANALYST_SYSTEM, ANALYST_USER, NO_RESULTS_RESPONSE
from agent.nodes.quadrails import context_guardrail
from tracing import get_langfuse, observe

_LOG_DIR = Path(__file__).resolve().parents[2] / "logs"

logger = logging.getLogger(__name__)


def _write_context_log(context_string: str, citations: list[dict]) -> None:
    """Writes the exact context sent to the LLM to logs/context.json."""
    try:
        _LOG_DIR.mkdir(exist_ok=True)
        payload = {
            "num_documents": len(citations),
            "context_length_chars": len(context_string),
            "citations": citations,
            "context_string": context_string,
        }
        with open(_LOG_DIR / "context.json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
    except OSError as exc:
        logger.warning("Could not write context log: %s", type(exc).__name__)

def _build_context_and_citations(context_documents: list) -> tuple[str, list[dict]]:
    """
    Formats documents into a delimited context string and extracts structured citations.
    Assigns a distinct [Doc X] ID to each chunk/parent for the LLM to cite easily.
    """
    if not context_documents:
        return "", []

    sections = []
    citations = []
    seen_citations = set()

    for i, doc in enumerate(context_documents, 1):
        meta = doc.metadata
        
        # Extract available metadata gracefully
        file_name = meta.get("file_name", "不明")
        header_1 = meta.get("header_1", "")
        header_2 = meta.get("header_2", "")
        folder = meta.get("folder_directory", "")
        page_num = meta.get("page_number", "") # Helpful if it's a PDF chunk
        
        # Build a logical hierarchy for the citation
        header_path = " > ".join(filter(None, [header_1, header_2]))
        
        # 1. Build the Context String block for the LLM
        # By giving it an explicit ID like [Doc 1], the LLM can cite it inline
        header_line = f"### [Doc {i}] Source: {file_name}"
        if header_path:
            header_line += f" | Section: {header_path}"
        if page_num:
            header_line += f" | Page: {page_num}"
            
        sections.append(f"{header_line}\n{doc.page_content}")

        # 2. Build the structured Citation list for your UI/Frontend
        # We use a unique key to deduplicate, so the UI doesn't list the exact same section twice
        cite_key = f"{file_name}:{header_path}:{page_num}"
        if cite_key not in seen_citations:
            seen_citations.add(cite_key)
            
            # Returning a dict is much better for frontends than a raw string
            citations.append({
                "doc_id": f"[Doc {i}]",
                "file_name": file_name,
                "section": header_path,
                "page": page_num,
                "folder": folder
            })

    context_string = "\n\n---\n\n".join(sections)
    return context_string, citations

@observe(name="analyst", as_type="chain")
def analyze(state: dict) -> dict:
    """LangGraph node: raw_query + context_documents -> final_answer + citations."""
    lf = get_langfuse()
    raw_query = state.get("raw_query", "")
    context_documents = state.get("context_documents", [])

    if lf:
        lf.update_current_span(input={"num_documents": len(context_documents)})

    if not context_documents:
        logger.warning("No context documents available for analysis.")
        return {"final_answer": NO_RESULTS_RESPONSE, "citations": []}

    # Generate the formatted string and the structured citations simultaneously
    context_string, citations = _build_context_and_citations(context_documents)

    # --- Guardrail: verify context is substantive before calling the LLM ---
    try:
        context_guardrail.invoke({"context_string": context_string})
    except ValueError:
        logger.warning("Context adequacy guardrail triggered. Returning no-results response.")
        if lf:
            lf.update_current_span(level="WARNING", status_message="context_guardrail_blocked")
        return {"final_answer": NO_RESULTS_RESPONSE, "citations": []}

    _write_context_log(context_string, citations)

    model_name = state.get("model_name", "")

    if "Claude" in model_name:
        response = claude_chat_completion(
            messages=[
                {"role": "system", "content": ANALYST_SYSTEM},
                {"role": "user", "content": ANALYST_USER.format(context=context_string, raw_query=raw_query)},
            ],
            temperature=0.0,
        )
    else:
        response = hf_chat_completion(
            messages=[
                {"role": "system", "content": ANALYST_SYSTEM},
                {"role": "user", "content": ANALYST_USER.format(context=context_string, raw_query=raw_query)},
            ],
            temperature=0.0,
        )

    final_answer = response["message"]["content"]

    logger.info("Analysis complete. Answer: %d chars, Citations: %d source(s)",
                len(final_answer), len(citations))

    if lf:
        lf.update_current_span(
            output={"answer_length": len(final_answer), "num_citations": len(citations)}
        )
    return {
        "final_answer": final_answer,
        "citations": citations,
    }