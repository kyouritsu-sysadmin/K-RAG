"""
External API integrations: Hugging Face Inference and Anthropic.

All functions return a normalised dict so callers never need to know
which provider was used.  On any failure the pipeline receives a
safe fallback dict — no exception, stack trace, or internal detail
is propagated to the user.

Each function is decorated with @observe so Langfuse v4 automatically
creates a child span/generation under the calling node's span.
lf.update_current_generation / update_current_span record structured I/O.
"""
import os
import logging

import requests
import anthropic
from dotenv import load_dotenv

from tracing import get_langfuse, observe

load_dotenv()

logger = logging.getLogger(__name__)


_HF_API_KEY = os.getenv("HF_API_KEY")
_HF_LLM_MODEL = os.getenv("HF_LLM_MODEL", "Qwen/Qwen3.5-27B")
_HF_RERANKER_MODEL = os.getenv("HF_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

# Timeout (connect_timeout_seconds, read_timeout_seconds)
_LLM_TIMEOUT: tuple[int, int] = (100, 120)
_RERANKER_TIMEOUT: tuple[int, int] = (100, 120)
_ANTHROPIC_TIMEOUT: float = 30.0
_USER_ERROR_MSG = "エラーが発生しました。しばらくしてからもう一度お試しください。"

if not _HF_API_KEY:
    logger.warning("HF_API_KEY is not set. HF endpoints will fail.")


def _hf_headers() -> dict:
    """Build HF request headers.  Raises RuntimeError if the key is absent."""
    if not _HF_API_KEY:
        raise RuntimeError("HF_API_KEY is not configured.")
    return {
        "Authorization": f"Bearer {_HF_API_KEY}",
        "Content-Type": "application/json",
        "X-Wait-For-Model": "true",
    }


# ── HF Chat Completion ────────────────────────────────────────────────────────

@observe(name="hf-chat", as_type="generation")
def hf_chat_completion(
    messages: list,
    temperature: float = 0.0,
    response_format: dict | None = None,
) -> dict:
    """
    Calls the HF Serverless Inference API for chat completions.
    Returns ``{"message": {"content": <str>}}`` on success or a safe
    fallback dict on any failure.
    """
    lf = get_langfuse()
    if lf:
        lf.update_current_generation(
            model=_HF_LLM_MODEL,
            model_parameters={"temperature": temperature, "max_tokens": 2048},
            input=messages,
        )

    url = "https://router.huggingface.co/v1/chat/completions"
    payload: dict = {
        "model": _HF_LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 2048,
    }
    if response_format:
        payload["response_format"] = response_format

    response = None
    try:
        response = requests.post(
            url,
            headers=_hf_headers(),
            json=payload,
            timeout=_LLM_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        content = ""
        if data.get("choices") and len(data["choices"]) > 0:
            msg = data["choices"][0].get("message", {})
            # Thinking models (Qwen/DeepSeek) use reasoning_content or put <think> in content
            content = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            if "<think>" in content and "</think>" in content:
                content = content.split("</think>")[-1].strip()

        if lf:
            lf.update_current_generation(output=content)
        return {"message": {"content": content}}

    except RuntimeError as exc:
        logger.error("LLM API configuration error: %s", exc)
        if lf:
            lf.update_current_generation(level="ERROR", status_message="config_error")
    except requests.exceptions.Timeout:
        logger.error("LLM API request timed out")
        if lf:
            lf.update_current_generation(level="ERROR", status_message="timeout")
    except requests.exceptions.ConnectionError:
        logger.error("LLM API connection error")
        if lf:
            lf.update_current_generation(level="ERROR", status_message="connection_error")
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        logger.error("LLM API HTTP error: %s", status)
        logger.debug("LLM API response body: %s", getattr(response, "text", "")[:500])
        if lf:
            lf.update_current_generation(level="ERROR", status_message=f"http_{status}")
    except (ValueError, KeyError) as exc:
        logger.error("LLM API response parse error: %s", type(exc).__name__)
        if lf:
            lf.update_current_generation(level="ERROR", status_message="parse_error")

    return {"message": {"content": _USER_ERROR_MSG}}


# ── HF Reranker helpers ───────────────────────────────────────────────────────

def _label_dict_to_score(item: dict) -> float:
    """
    Convert a single HF text-classification label dict to a relevance score.

    The API returns either:
      - {"label": "LABEL_1", "score": 0.92}  → relevant class  → use score directly
      - {"label": "LABEL_0", "score": 0.08}  → not-relevant class → flip: 1 - score
      - {"score": 0.85}                       → no label (raw logit) → use directly
    """
    label = item.get("label", "")
    score = float(item.get("score", 0.0))
    if label in ("LABEL_0", "not_relevant", "contradiction"):
        return 1.0 - score
    return score


def _label_list_to_score(label_list: list) -> float:
    """
    Extract a relevance score from a per-document label list.

    HF text-classification returns both labels sorted by score descending,
    e.g. [{"label":"LABEL_1","score":0.92}, {"label":"LABEL_0","score":0.08}].
    We always prefer the explicit LABEL_1 entry; fall back to flipping LABEL_0.
    """
    label1_score: float | None = None
    label0_score: float | None = None
    no_label_score: float | None = None
    for entry in label_list:
        if not isinstance(entry, dict):
            continue
        label = entry.get("label", "")
        s = float(entry.get("score", 0.0))
        if label in ("LABEL_1", "relevant"):
            label1_score = s
        elif label in ("LABEL_0", "not_relevant"):
            label0_score = s
        elif not label and no_label_score is None:
            no_label_score = s
    if label1_score is not None:
        return label1_score
    if label0_score is not None:
        return 1.0 - label0_score
    return no_label_score or 0.0


# ── HF Reranker ───────────────────────────────────────────────────────────────
@observe(name="hf-rerank", as_type="span")
def hf_rerank(query: str, documents: list) -> list:
    """
    Calls the HF Serverless Inference API for cross-encoder reranking.
    Returns a list of float scores (same length as *documents*).
    On any failure returns a list of 0.0 so the caller can still continue.
    """
    lf = get_langfuse()

    if not documents:
        return []

    if lf:
        lf.update_current_span(input={"num_docs": len(documents)})

    url = f"https://router.huggingface.co/hf-inference/models/{_HF_RERANKER_MODEL}"
    payload = {
        "inputs": [{"text": query, "text_pair": doc} for doc in documents]
    }

    response = None
    try:
        response = requests.post(
            url,
            headers=_hf_headers(),
            json=payload,
            timeout=_RERANKER_TIMEOUT,
        )
        response.raise_for_status()
        raw = response.json()

        # PRE-ALLOCATE SCORES to ensure 1:1 alignment with documents
        scores: list[float] = [0.0] * len(documents)

        # Normalise the raw response into a flat list to iterate over.
        # The HF inference API can return several shapes:
        #   Case A – plain floats:           [0.9, 0.5, ...]
        #   Case B – TEI dicts with index:   [{"index":0,"score":0.9}, ...]
        #   Case C – label dicts (flat):     [{"label":"LABEL_0","score":0.01}, ...]
        #   Case D – per-doc label pairs:    [[{"label":"LABEL_1",...},{...}], ...]
        #   Case E – single-wrapper list:    [[doc0, doc1, ...]]  ← API batches all in one list
        items: list = raw if isinstance(raw, list) else []

        # Unwrap single-wrapper: [[d0, d1, ...]] → [d0, d1, ...]
        if len(items) == 1 and isinstance(items[0], list):
            items = items[0]

        # Case A: flat float list
        if items and all(isinstance(x, (int, float)) for x in items):
            for i, x in enumerate(items):
                if i < len(scores):
                    scores[i] = float(x)

        else:
            for i, item in enumerate(items):
                if i >= len(scores):
                    break

                # Case D: per-doc label list  [{"label":"LABEL_1","score":0.9}, ...]
                if isinstance(item, list):
                    scores[i] = _label_list_to_score(item)

                elif isinstance(item, dict):
                    if "index" in item:
                        # Case B: TEI format — index tells us which doc this score belongs to
                        idx = int(item["index"])
                        if 0 <= idx < len(scores):
                            scores[idx] = float(item.get("score", 0.0))
                        else:
                            logger.warning("Reranker index out of bounds: %d", idx)
                    else:
                        # Case C: single label dict per doc
                        scores[i] = _label_dict_to_score(item)

                else:
                    logger.warning("Unexpected item type in reranker response: %s", type(item))

        if len(scores) != len(documents):
            logger.error(
                "Reranker returned %d scores for %d documents; received body: %s",
                len(scores), len(documents), str(raw)[:200]
            )
            if lf:
                lf.update_current_span(
                    level="ERROR",
                    status_message="score_count_mismatch",
                    output={"expected": len(documents), "received": len(scores)},
                )
            return [0.0] * len(documents)

        # Log full body only in debug mode
        logger.debug("Reranker API response body: %s", str(raw)[:500])

        if lf:
            lf.update_current_span(output={"num_scores": len(scores)})
        return scores

    except RuntimeError as exc:
        logger.error("Reranker API configuration error: %s", exc)
        if lf:
            lf.update_current_span(level="ERROR", status_message="config_error")
    except requests.exceptions.Timeout:
        logger.error("Reranker API request timed out")
        if lf:
            lf.update_current_span(level="ERROR", status_message="timeout")
    except requests.exceptions.ConnectionError:
        logger.error("Reranker API connection error")
        if lf:
            lf.update_current_span(level="ERROR", status_message="connection_error")
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        logger.error("Reranker API HTTP error: %s", status)
        logger.debug("Reranker API response body: %.500s", getattr(response, "text", ""))
        if lf:
            lf.update_current_span(level="ERROR", status_message=f"http_{status}")
    except (ValueError, KeyError) as exc:
        logger.error("Reranker API response parse error: %s", type(exc).__name__)
        if lf:
            lf.update_current_span(level="ERROR", status_message="parse_error")

    return [0.0] * len(documents)

# ── Anthropic (Claude) ────────────────────────────────────────────────────────

@observe(name="anthropic-generation", as_type="generation")
def claude_chat_completion(messages: list, temperature: float = 0.0) -> dict:
    """
    Calls the Anthropic API.
    Returns ``{"message": {"content": <str>}}`` on success or a safe
    fallback dict on any failure.
    """
    lf = get_langfuse()
    if lf:
        lf.update_current_generation(
            model="claude-haiku-4-5-20251001",
            model_parameters={"temperature": temperature, "max_tokens": 2048},
            input=messages,
        )

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        logger.warning("ANTHROPIC_API_KEY is missing.")
        if lf:
            lf.update_current_generation(level="ERROR", status_message="missing_api_key")
        return {"message": {"content": _USER_ERROR_MSG}}

    client = anthropic.Anthropic(
        api_key=api_key,
        timeout=_ANTHROPIC_TIMEOUT,
    )

    system_prompt = next(
        (m["content"] for m in messages if m["role"] == "system"), ""
    )
    user_messages = [m for m in messages if m["role"] != "system"]

    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=2048,
            temperature=temperature,
            system=system_prompt,
            messages=user_messages,
        )
        content = response.content[0].text
        if lf:
            lf.update_current_generation(
                output=content,
                usage_details={
                    "input": response.usage.input_tokens,
                    "output": response.usage.output_tokens,
                },
            )
        return {"message": {"content": content}}

    except anthropic.APITimeoutError:
        logger.error("Anthropic API request timed out")
        if lf:
            lf.update_current_generation(level="ERROR", status_message="timeout")
    except anthropic.RateLimitError:
        logger.warning("Anthropic API rate limit reached")
        if lf:
            lf.update_current_generation(level="ERROR", status_message="rate_limit")
    except anthropic.AuthenticationError:
        logger.error("Anthropic API authentication failed — check ANTHROPIC_API_KEY")
        if lf:
            lf.update_current_generation(level="ERROR", status_message="auth_error")
    except anthropic.APIConnectionError:
        logger.error("Anthropic API connection error")
        if lf:
            lf.update_current_generation(level="ERROR", status_message="connection_error")
    except anthropic.APIStatusError as exc:
        logger.error("Anthropic API status error: %s", exc.status_code)
        if lf:
            lf.update_current_generation(level="ERROR", status_message=f"status_{exc.status_code}")
    except (IndexError, AttributeError) as exc:
        logger.error("Anthropic API response parse error: %s", type(exc).__name__)
        if lf:
            lf.update_current_generation(level="ERROR", status_message="parse_error")

    return {"message": {"content": _USER_ERROR_MSG}}
