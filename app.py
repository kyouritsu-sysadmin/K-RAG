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

# ── Chat loop ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("質問を入力してください..."):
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
