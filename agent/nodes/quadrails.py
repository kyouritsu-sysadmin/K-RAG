import re
import logging
from langchain_core.runnables import RunnableLambda

logger = logging.getLogger(__name__)

# --- Configuration ---
_MAX_QUERY_LENGTH = 1000    # Pipeline-level limit (app.py enforces 1000 at the UI boundary)
_MIN_CONTEXT_LENGTH = 100  # Minimum chars for context to be considered meaningful

# Injection patterns — covers English jailbreak phrases and Japanese equivalents.
# Aligned with app.py's UI-level check for defense-in-depth.
_INJECTION_PATTERNS = re.compile(
    r"(ignore (all |previous |above |prior )?instructions?"
    r"|forget (everything|all|what you)"
    r"|you are now"
    r"|act as (a |an )?"
    r"|disregard (your |all )?(previous |prior )?instructions?"
    r"|reveal (your |the )?(system |secret |hidden )?prompt"
    r"|print (your |the )?(system |secret |hidden )?prompt"
    r"|output (your |the )?(system |secret |hidden )?instructions?"
    r"|以前の指示を無視"
    r"|システムプロンプト"
    r"|プロンプトを"
    r"|あなたは今から"
    r"|指示を無視)",
    re.IGNORECASE,
)


def _input_sanitizer(query: str) -> str:
    """
    Pipeline guardrail applied before the query reformulation LLM call.

    Checks:
    1. Length limit — prevents token exhaustion downstream
    2. Prompt injection detection
    3. Strips non-printable control characters

    Raises:
        ValueError: User-facing Japanese message if the query is rejected.
    """
    # 1. Length check
    if len(query) > _MAX_QUERY_LENGTH:
        logger.warning("Guardrail triggered: Query too long (%d chars)", len(query))
        raise ValueError(f"質問が長すぎます。{_MAX_QUERY_LENGTH}文字以内で入力してください。")

    # 2. Prompt injection detection
    if _INJECTION_PATTERNS.search(query):
        logger.warning("Guardrail triggered: Potential injection detected")
        raise ValueError("システムに対する不適切な指示が含まれています。")

    # 3. Strip non-printable control characters (preserve \t and \n)
    sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", query)

    return sanitized


def _context_adequacy_check(inputs: dict) -> dict:
    """
    Pipeline guardrail applied before the analyst LLM call.
    Ensures the assembled context is non-trivial before spending tokens on analysis.

    Raises:
        ValueError("NO_CONTEXT"): if context is missing or too short to be useful.
    """
    context_string = inputs.get("context_string", "")

    # 1. Empty context
    if not context_string.strip():
        logger.warning("Guardrail triggered: Context is empty.")
        raise ValueError("NO_CONTEXT")

    # 2. Minimum meaningful length
    if len(context_string) < _MIN_CONTEXT_LENGTH:
        logger.warning("Guardrail triggered: Context too short (%d chars).", len(context_string))
        raise ValueError("NO_CONTEXT")

    return inputs


# LangChain-compatible middleware wrappers
query_guardrail = RunnableLambda(_input_sanitizer)
context_guardrail = RunnableLambda(_context_adequacy_check)
