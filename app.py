"""
Streamlit UI for the Agentic RAG Pipeline.

Run with:
    cd rag
    streamlit run app.py
"""
import sys
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Ensure the package root is on sys.path when the script is invoked directly.
# Streamlit adds the script directory automatically; this guard handles any
# other invocation method without duplicating the entry.
_pkg_root = str(Path(__file__).parent.resolve())
if _pkg_root not in sys.path:
    sys.path.insert(0, _pkg_root)

# ── Logging setup ─────────────────────────────────────────────────────────────
_LOG_DIR = Path(__file__).parent / "logs"
_LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        RotatingFileHandler(
            filename=str(_LOG_DIR / "pipeline_execution.log"),
            maxBytes=5 * 1024 * 1024,   # 5 MB per file
            backupCount=3,
            encoding="utf-8",
        ),
    ],
)

logger = logging.getLogger(__name__)

# ── Imports (after path/logging setup) ───────────────────────────────────────
import contextlib
import re
import streamlit as st
from agent.graph import create_graph
from tracing import get_langfuse

st.set_page_config(
    page_title="共立 RAG アシスタント",
    page_icon="🏭",
    layout="wide",
)

st.title("共立電機 製造データ RAG アシスタント")
st.caption("アクションプランや製造データについて日本語で質問してください")


@st.cache_resource
def get_graph():
    """Compile the LangGraph once and reuse across requests."""
    return create_graph()


graph = get_graph()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Input sanitisation ────────────────────────────────────────────────────────
_MAX_QUERY_LENGTH = 1000

_INJECTION_PATTERNS = re.compile(
    r"(ignore (all |previous |above |prior )?instructions?"
    r"|forget (everything|all|what you)"
    r"|you are now"
    r"|act as (a |an )?"
    r"|disregard (your |all )?(previous |prior )?instructions?"
    r"|reveal (your |the )?(system |secret |hidden )?prompt"
    r"|print (your |the )?(system |secret |hidden )?prompt"
    r"|output (your |the )?(system |secret |hidden )?instructions?)",
    re.IGNORECASE,
)


def sanitize_query(text: str) -> tuple[bool, str]:
    """
    Validates and cleans the user query.
    Returns (is_valid, cleaned_text_or_error_message).
    """
    text = text.strip()

    if not text:
        return False, "質問を入力してください。"

    if len(text) > _MAX_QUERY_LENGTH:
        return False, f"質問が長すぎます。{_MAX_QUERY_LENGTH}文字以内で入力してください（現在: {len(text)}文字）。"

    # Strip ASCII control characters (preserve common whitespace \n, \t)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    if _INJECTION_PATTERNS.search(cleaned):
        logger.warning("Potential prompt injection attempt blocked (%.80s chars)", len(cleaned))
        return False, "このような質問には回答できません。別の質問を入力してください。"

    return True, cleaned


# ── Chat loop ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("質問を入力してください..."):
    is_valid, result_or_error = sanitize_query(prompt)

    if not is_valid:
        st.warning(result_or_error)
    else:
        prompt = result_or_error
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        lf = get_langfuse()
        with contextlib.ExitStack() as stack:
            if lf:
                stack.enter_context(
                    lf.start_as_current_observation(name="rag-pipeline", as_type="agent")
                )
                lf.set_current_trace_io(input={"query": prompt})

            try:
                with st.spinner("検索・分析中..."):
                    result = graph.invoke({"raw_query": prompt})
                answer = result.get("final_answer", "回答を生成できませんでした。")
                citations = result.get("citations", [])
                if lf:
                    lf.set_current_trace_io(
                        output={"answer": answer, "num_citations": len(citations)}
                    )
            except Exception:
                logger.exception("Unhandled error during graph execution")
                answer = "システムエラーが発生しました。しばらくしてからもう一度お試しください。"
                citations = []
                if lf:
                    lf.update_current_span(level="ERROR", status_message="unhandled_exception")

        if lf:
            lf.flush()

        with st.chat_message("assistant"):
            st.markdown(answer)

            if citations:
                with st.expander("参照元ファイル", expanded=False):
                    for cite in citations:
                        if isinstance(cite, dict):
                            doc_id = cite.get("doc_id", "")
                            file_name = cite.get("file_name", "不明")
                            section = cite.get("section", "")
                            cite_str = f"{doc_id} {file_name}"
                            if section:
                                cite_str += f" — {section}"
                            st.markdown(f"- {cite_str}")
                        else:
                            st.markdown(f"- {cite}")

        # Persist to session state
        full_response = answer
        if citations:
            cite_strs = []
            for cite in citations:
                if isinstance(cite, dict):
                    file_name = cite.get("file_name", "不明")
                    section = cite.get("section", "")
                    cite_str = file_name + (f" — {section}" if section else "")
                    cite_strs.append(cite_str)
                else:
                    cite_strs.append(str(cite))
            full_response += "\n\n---\n**参照元:** " + ", ".join(cite_strs)
        st.session_state.messages.append({"role": "assistant", "content": full_response})


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("システム情報")
    st.markdown("""
    **パイプライン構成:**
    1. クエリ変換・拡張
    2. ベクトル検索
    3. セマンティック再ランク付け
    4. 親ドキュメント取得
    5. 分析・回答生成
    """)

    if st.button("チャット履歴をクリア"):
        st.session_state.messages = []
        st.rerun()
