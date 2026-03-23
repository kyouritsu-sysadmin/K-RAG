"""
Streamlit UI for the Agentic RAG Pipeline.

Run with:
    cd rag
    streamlit run app.py
"""
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.resolve()))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(Path(__file__).parent / "pipeline_execution.log"), encoding="utf-8")
    ]
)

import streamlit as st
from agent.graph import create_graph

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

if prompt := st.chat_input("質問を入力してください..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("検索・分析中..."):
            result = graph.invoke({"raw_query": prompt})

        answer = result.get("final_answer", "エラーが発生しました。")
        citations = result.get("citations", [])

        st.markdown(answer)

        if citations:
            with st.expander("参照元ファイル", expanded=False):
                for cite in citations:
                    st.markdown(f"- {cite}")

    full_response = answer
    if citations:
        full_response += "\n\n---\n**参照元:** " + ", ".join(citations)
    st.session_state.messages.append({"role": "assistant", "content": full_response})


with st.sidebar:
    st.header("システム情報")
    st.markdown("""
    **モデル構成:**
    - Embedding: `bge-m3`
    - LLM: HF API (`Qwen/QwQ-32B-Preview`)
    - Reranker: HF API (`bge-reranker-v2-m3`)
    
    **パイプライン:**
    1. クエリ変換
    2. ベクトル検索 (Top 20)
    3. リランキング (Top 5)  
    4. 親ドキュメント取得
    5. LLM分析・回答生成
    """)

    if st.button("チャット履歴をクリア"):
        st.session_state.messages = []
        st.rerun()
