# RAG Pipeline — Architecture (Current)

> Updated: 2026-03-26
> Reflects: multi-query reformulation, two-layer guardrails, metadata filter retry, parent-document token budgeting

---

## Pipeline Flowchart

```mermaid
flowchart TD
    %% ── Styles ──────────────────────────────────────────────────────────────
    classDef guardrail  fill:#e74c3c,stroke:#c0392b,color:#fff,font-weight:bold
    classDef llm        fill:#8e44ad,stroke:#6c3483,color:#fff
    classDef storage    fill:#e67e22,stroke:#d35400,color:#fff
    classDef api        fill:#27ae60,stroke:#1e8449,color:#fff
    classDef decision   fill:#2980b9,stroke:#1a5276,color:#fff
    classDef terminal   fill:#2c3e50,stroke:#1a252f,color:#fff
    classDef ui         fill:#16a085,stroke:#0e6655,color:#fff
    classDef node_box   fill:#ecf0f1,stroke:#bdc3c7,color:#2c3e50

    %% ── Entry ───────────────────────────────────────────────────────────────
    USER(["👤 User Query"]):::terminal

    %% ── Layer 0: Streamlit UI ────────────────────────────────────────────────
    subgraph UI_LAYER ["  🖥️  Layer 0 — Streamlit UI  ·  app.py  "]
        direction TB
        CHAT["st.chat_input"]:::ui
        UI_SAN{"UI Sanitizer\n① Empty check\n② Length ≤ 1,000 chars\n③ Strip control chars\n④ Injection regex\n   EN + JP patterns"}:::guardrail
        UI_WARN(["⚠️  st.warning\nNo graph invoked"]):::terminal
    end

    USER --> CHAT
    CHAT --> UI_SAN
    UI_SAN -- "❌ Invalid" --> UI_WARN
    UI_SAN -- "✅ Cleaned\ngraph.invoke(raw_query)" --> N1_ENTRY

    %% ── Node 1: Query Reformulator ───────────────────────────────────────────
    subgraph N1 ["  🔧  Node 1 — Query Reformulator  ·  query_reformulator.py  "]
        direction TB
        N1_ENTRY["reformulate_query"]:::node_box
        QG{"🛡️ Input Guardrail\nquadrails.py\n① Length ≤ 500 chars\n② Injection patterns\n③ Strip control chars"}:::guardrail
        QG_ERR["error_message = str(e)\nrefined_queries = []"]:::terminal
        CLAUDE["☁️  Claude API\nclaude-sonnet-4-6\ntemp = 0.1\nJSON mode"]:::llm
        PYDANTIC["Pydantic Validation\nReformulatedResponse"]:::node_box
        QUERIES["3 × Refined Queries\nFilters: year · month · dept"]
        LLM_FALLBACK["fallback:\nrefined_queries = [safe_query]"]:::terminal
    end

    N1_ENTRY --> QG
    QG -- "❌ Blocked" --> QG_ERR
    QG -- "✅ safe_query" --> CLAUDE
    CLAUDE --> PYDANTIC
    PYDANTIC -- "✅ Parsed" --> QUERIES
    PYDANTIC -- "❌ Parse / LLM error" --> LLM_FALLBACK

    %% ── Graph routing after Node 1 ───────────────────────────────────────────
    QG_ERR --> COND1
    QUERIES --> COND1
    LLM_FALLBACK --> COND1

    COND1{"_check_reformulator\nerror_message set?"}:::decision
    COND1 -- "blocked" --> NO_RESULTS
    COND1 -- "ok" --> N2_ENTRY

    %% ── Node 2: Vector Retriever ─────────────────────────────────────────────
    subgraph N2 ["  🔍  Node 2 — Multi-Query Vector Retriever  ·  retriever.py  "]
        direction TB
        N2_ENTRY["retrieve"]:::node_box
        EMBED["Ollama  bge-m3\nEmbed all query variants\n(parallel)"]:::api
        CHROMA[("ChromaDB\nChild Chunks\nVector Index")]:::storage
        META_FILT{"Metadata Filter?\nyear / department\nin file_name"}:::decision
        RETRY["Retry without\nfilters"]
        DEDUP["Deduplicate across queries\nKeep best cosine score per ID\nSort by similarity ↓"]
        CHILDREN["retrieved_children\nList[Document]\n+ cosine_similarity metadata"]
    end

    N2_ENTRY --> EMBED
    EMBED --> CHROMA
    CHROMA --> META_FILT
    META_FILT -- "0 results → retry" --> RETRY
    RETRY --> DEDUP
    META_FILT -- "Results found" --> DEDUP
    DEDUP --> CHILDREN

    CHILDREN --> COND2{"_check_retrieved\nretrieved_children?"}:::decision
    COND2 -- "empty → no_results" --> NO_RESULTS
    COND2 -- "has_results" --> N3_ENTRY

    %% ── Node 3: Reranker ─────────────────────────────────────────────────────
    subgraph N3 ["  📊  Node 3 — Cross-Encoder Reranker  ·  reranker.py  "]
        direction TB
        N3_ENTRY["rerank"]:::node_box
        HF_RR["HF API\nbge-reranker-v2-m3\nAnchor = raw_query"]:::api
        THRESH{"Threshold Filter\nscore ≥ 0.55\nKeep Top K = 20"}:::decision
        RANKED["reranked_children\nSorted by cross-encoder score ↓"]
        DBG["📁 reranker_debug.json\nAll scores written to disk"]
    end

    N3_ENTRY --> HF_RR
    HF_RR --> THRESH
    HF_RR -.->|"debug"| DBG
    THRESH -- "Above threshold" --> RANKED
    THRESH -- "All below threshold\n→ empty" --> COND3

    RANKED --> COND3{"_check_reranked\nreranked_children?"}:::decision
    COND3 -- "empty → no_results" --> NO_RESULTS
    COND3 -- "has_reranked" --> N4_ENTRY

    %% ── Node 4: Context Assembler ────────────────────────────────────────────
    subgraph N4 ["  📦  Node 4 — Context Assembler  ·  context_assembler.py  "]
        direction TB
        N4_ENTRY["assemble_context"]:::node_box
        GROUP["Group children\nby parent_id\nTrack best reranker score"]
        CONC_IO["Concurrent I/O\nThreadPoolExecutor × 10\nFetch parent docs"]
        PSTORE[("Local File Store\nParent Documents\n.json  ·  path-safe load")]:::storage
        SORT_P["Sort parents by\nbest child score ↓"]
        BUDGET{"Token Budget\ntiktoken  cl100k_base\n≤ 28,000 tokens"}:::decision
        ADD_P["Add full parent doc"]
        ADD_C["Fallback: add child chunks\nof oversized parent"]
        CTX_DOCS["context_documents\nList[Document]\n(parents + fallback children)"]
    end

    N4_ENTRY --> GROUP
    GROUP --> CONC_IO
    CONC_IO --> PSTORE
    PSTORE --> SORT_P
    SORT_P --> BUDGET
    BUDGET -- "Parent fits" --> ADD_P
    BUDGET -- "Too large" --> ADD_C
    ADD_P --> CTX_DOCS
    ADD_C --> CTX_DOCS

    CTX_DOCS --> N5_ENTRY

    %% ── Node 5: Analyst ──────────────────────────────────────────────────────
    subgraph N5 ["  🧠  Node 5 — Analyst  ·  analyst.py  "]
        direction TB
        N5_ENTRY["analyze"]:::node_box
        EMPTY_CHK{"context_documents\nempty?"}:::decision
        BUILD_CTX["_build_context_and_citations\nAssign [Doc 1], [Doc 2]…\nBuild citation dicts"]
        CTX_GUARD{"🛡️ Context Adequacy\nGuardrail  ·  quadrails.py\n① Non-empty\n② Length ≥ 100 chars"}:::guardrail
        CTX_FALLBACK(["Return\nNO_RESULTS_RESPONSE\nno LLM call"]):::terminal
        HF_LLM["HF API\nQwen/QwQ-32B-Preview\ntemp = 0.0  (grounded)"]:::llm
        ANSWER["final_answer\nMarkdown + inline [Doc X] cites\ncitations: List[dict]"]
    end

    N5_ENTRY --> EMPTY_CHK
    EMPTY_CHK -- "Yes → skip LLM" --> CTX_FALLBACK
    EMPTY_CHK -- "No" --> BUILD_CTX
    BUILD_CTX --> CTX_GUARD
    CTX_GUARD -- "❌ Inadequate" --> CTX_FALLBACK
    CTX_GUARD -- "✅ Adequate" --> HF_LLM
    HF_LLM --> ANSWER

    %% ── No Results Handler ───────────────────────────────────────────────────
    subgraph NR_BOX ["  ❌  No Results / Guardrail Block Handler  "]
        NO_RESULTS["_no_results_handler\nUses error_message if set\nFallback → NO_RESULTS_RESPONSE\n(JP retry guidance)"]:::terminal
    end

    %% ── END ──────────────────────────────────────────────────────────────────
    ANSWER --> RENDER
    CTX_FALLBACK --> RENDER
    NO_RESULTS --> RENDER

    subgraph OUT ["  🖥️  UI Output  ·  app.py  "]
        RENDER["st.chat_message\nMarkdown answer\n+ Expandable citations\n  (doc_id · file_name · section)"]:::ui
    end

    RENDER --> DONE(["🏁 END"]):::terminal
```

---

## What Changed vs. the Original Architecture

| Component | Before | After |
|-----------|--------|-------|
| **UI layer** | Raw prompt passed directly to `graph.invoke()` | `sanitize_query()` — length, control chars, injection regex — blocks before graph entry |
| **Query construction** | Single raw query sent to LLM | **Input guardrail** (length + injection) → Claude generates **3 query variants** + structured filters |
| **Metadata filtering** | None | Extracts `year`, `month`, `department` from query; ChromaDB `where` filter; auto-retry without filter on 0 results |
| **Vector search** | Single embedding query | **Multi-embedding** — all variants queried simultaneously; deduplication keeps best cosine score per chunk |
| **Reranker anchor** | Reformulated query | **Original `raw_query`** (precision anchor; reformulations were for recall only) |
| **Context assembly** | Simple list of chunks | Parent-document retrieval via concurrent I/O; **token budget** (tiktoken, 28k); fallback to child chunks if parent too large |
| **Pre-LLM context check** | None | **Context adequacy guardrail** — blocks LLM call if context is empty or < 100 chars |
| **Error routing** | Single `no_results` handler | `error_message` field in state; conditional edge after Node 1 short-circuits on guardrail block; handler surfaces guardrail message to user |
| **`quadrails.py`** | Dead code (non-existent LangChain APIs) | Real `RunnableLambda` guardrails — `query_guardrail` and `context_guardrail` — actually wired into their nodes |

---

## AgentState Schema

```python
class AgentState(TypedDict):
    raw_query:          str                  # Original user input (unchanged throughout)
    refined_queries:    List[str]            # 3× LLM-generated search variants
    metadata_filters:   Optional[dict]       # {year, month, department} extracted by LLM
    retrieved_children: List[Document]       # Raw vector search hits (with cosine_similarity)
    reranked_children:  List[Document]       # Filtered + scored by cross-encoder
    context_documents:  List[Document]       # Parents (or fallback children) within token budget
    final_answer:       str                  # Markdown answer with [Doc X] inline citations
    citations:          List[dict]           # [{doc_id, file_name, section, page, folder}]
    error_message:      Optional[str]        # Set by guardrail blocks; surfaces in no_results handler
```

---

## Guardrail Summary

| Guardrail | Location | Checks | On Block |
|-----------|----------|--------|----------|
| **UI Sanitizer** | `app.py · sanitize_query()` | Empty · length ≤ 1,000 · control chars · EN/JP injection regex | `st.warning` inline — graph never called |
| **Input Guardrail** | `query_reformulator.py` via `quadrails.query_guardrail` | Length ≤ 500 · injection patterns · control chars | `error_message` set → `_check_reformulator` routes to `no_results` |
| **Context Adequacy Guardrail** | `analyst.py` via `quadrails.context_guardrail` | Non-empty · length ≥ 100 chars | Returns `NO_RESULTS_RESPONSE` — no LLM call |

---

## Model & Service Map

| Role | Model / Service | Config |
|------|----------------|--------|
| Embedding | Ollama `bge-m3` | Local · `EMBEDDING_MODEL` env var |
| Query reformulation | Claude `claude-sonnet-4-6` | Anthropic API · temp 0.1 |
| Vector store | ChromaDB (persistent) | Local · `CHROMA_PERSIST_DIR` env var |
| Reranker | HF API `bge-reranker-v2-m3` | `HF_RERANKER_MODEL` env var · threshold 0.55 |
| Parent store | Local filesystem `.json` | `PARENT_STORE_DIR` env var |
| Analysis / Generation | HF API `Qwen/QwQ-32B-Preview` | `HF_LLM_MODEL` env var · temp 0.0 |
