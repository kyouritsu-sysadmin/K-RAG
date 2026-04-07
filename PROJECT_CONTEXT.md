# Project Context: Kyoritsu MultiAgentic RAG

> Last updated: 2026-03-31
> Branch: advance

---

## 1. Project Identity

**What it is:** A Japanese-language RAG (Retrieval-Augmented Generation) system built for Kyoritsu (共立電機製作所). It answers questions grounded exclusively in internal company documents — manufacturing reports, department records, and operational data.

**Primary use today:** Single-purpose Q&A tool over a ChromaDB document store, accessed via a chat UI.

**Direction:** Being extended into a multipurpose internal tool. The architecture, UI, and API are all designed to accommodate additional capabilities beyond document Q&A.

**Tech stack at a glance:**

| Layer | Technology |
|---|---|
| Frontend | Next.js 16, React 19, TypeScript 5, assistant-ui, Tailwind CSS v4 |
| API | FastAPI (Python), uvicorn on `:8000` |
| Agent pipeline | LangGraph (StateGraph, 5 nodes) |
| Vector store | ChromaDB (local persistent) |
| Embedding | Ollama `bge-m3` (local) |
| Reranker | HF API `BAAI/bge-reranker-v2-m3` |
| LLM (generation) | HF API `Qwen/QwQ-32B-Preview` (default) or Claude |
| LLM (reformulation) | Anthropic `claude-sonnet-4-6` |
| Observability | Langfuse v4 (optional) |

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     Next.js UI (ui/)                        │
│  Thread → Composer → MyRuntimeProvider (ChatModelAdapter)   │
└─────────────────────┬───────────────────────────────────────┘
                      │  POST /app/v1/chat
                      │  { raw_query, model_name }
┌─────────────────────▼───────────────────────────────────────┐
│                  FastAPI (main.py / api/)                    │
│              CORS: localhost:3000 allowed                    │
└─────────────────────┬───────────────────────────────────────┘
                      │  graph.ainvoke(AgentState)
┌─────────────────────▼───────────────────────────────────────┐
│              LangGraph Pipeline (agent/)                    │
│  [1] Query Reformulator → [2] Retriever → [3] Reranker      │
│  → [4] Context Assembler → [5] Analyst                      │
└──────┬──────────────┬──────────────────────────┬────────────┘
       │              │                          │
  Claude API     ChromaDB +              HF API (reranker
  (reformulate)  Ollama embed            + LLM generation)
  (or analyst)   (local)                (remote)
```

Two frontends exist in this repo:
- **`ui/`** — Next.js + assistant-ui. **Active / primary.**
- **`app.py`** — Streamlit. Legacy; still functional but not the focus.

---

## 3. Backend: FastAPI + LangGraph Pipeline

### Entry Point

- **`main.py`** — Creates FastAPI app, adds CORS middleware (origin: `localhost:3000`), registers routers, runs uvicorn on `:8000`

### API Endpoint

**`api/routes.py`**
- `GET /app/` — Health check
- `POST /app/v1/chat` — Main endpoint
  - Input (`api/schema.py`): `ChatRequest { raw_query: str (max 1000), model_name?: str }`
  - Output: `ChatResponse { answers: str, citations: List[Citation] }`
  - Citation shape: `{ doc_id, file_name, folder }`
  - Calls `graph.ainvoke()` → returns state → maps to response

### LangGraph Agent State

**`agent/state.py`** — `AgentState` TypedDict:

```python
{
  raw_query: str,               # Original user input (never mutated)
  model_name: Optional[str],
  refined_queries: List[str],   # 3x Claude-generated variants
  metadata_filters: Optional[dict],  # {year, month, department}
  retrieved_children: List[Document],
  reranked_children: List[Document],
  context_documents: List[Document],
  final_answer: str,
  citations: List[dict],
  error_message: Optional[str]  # Set by guardrails; triggers no_results path
}
```

### Pipeline Nodes (`agent/nodes/`)

**Node 1 — Query Reformulator** (`query_reformulator.py`)
- Input guardrail: length ≤ 300 chars, injection patterns, control char stripping
- Calls Claude `claude-sonnet-4-6` (temp=0.1, JSON mode) to produce:
  - 3 semantically diverse search query variants
  - Structured metadata filters: `year`, `month`, `department`
- Pydantic validation; fallback to sanitized raw query on LLM/parse error
- On guardrail block: sets `error_message` → graph routes to `no_results`

**Node 2 — Retriever** (`retriever.py`)
- Embeds all refined queries via Ollama `bge-m3` (local)
- Queries ChromaDB in parallel for each embedding
- Applies metadata `where` filters if extracted; auto-retries without filters on 0 results
- Deduplicates by chunk ID (keeps best cosine similarity score)

**Node 3 — Reranker** (`reranker.py`)
- Calls HF API `BAAI/bge-reranker-v2-m3` with anchor = `raw_query` (not reformulated)
- Filters by threshold (default 0.55), keeps top 20
- Fallback: if all scores are zero, falls back to cosine similarity order

**Node 4 — Context Assembler** (`context_assembler.py`)
- Groups reranked children by `parent_id`
- Loads parent documents concurrently from JSON file store (`ThreadPoolExecutor x10`)
- Sorts parents by best child reranker score
- Token budgeting with tiktoken `cl100k_base`: stays within 28,000 tokens
- Adds full parent docs; falls back to child chunks if parent exceeds budget

**Node 5 — Analyst** (`analyst.py`)
- Context adequacy guardrail: context must be ≥ 100 chars
- Formats context with `[Doc 1]`, `[Doc 2]` labels for inline citation
- Calls HF API Qwen (or Claude if `model_name` contains "Claude") with temp=0.0
- Returns `final_answer` (markdown with `[Doc X]` cites) + structured `citations` list

### Conditional Routing (`agent/graph.py`)

```
reformulator → check error_message → (blocked) → no_results → END
                                   → (ok)      → retriever
retriever    → check results       → (empty)   → no_results → END
                                   → (has)     → reranker
reranker     → check results       → (empty)   → no_results → END
                                   → (has)     → context_assembler → analyst → END
```

### Guardrails Summary

| Guardrail | Location | Condition | On Block |
|---|---|---|---|
| UI Sanitizer | `app.py` | length ≤ 1000, control chars, EN/JP injection regex | `st.warning`, no graph call |
| Input Guardrail | `query_reformulator.py` via `quadrails.py` | length ≤ 300, injection patterns | `error_message` set → routed to no_results |
| Context Adequacy | `analyst.py` via `quadrails.py` | context non-empty, ≥ 100 chars | Returns NO_RESULTS_RESPONSE, no LLM call |

### Observability

- `tracing.py` — Langfuse v4 `@observe()` decorators on each node
- Active only when `LANGFUSE_SECRET_KEY` + `LANGFUSE_PUBLIC_KEY` are set in `.env`
- Debug logs written to `logs/retrieval.json`, `logs/reranker.json`, `logs/context.json`
- Rotating file log: `logs/pipeline_execution.log` (5 MB × 3 backups)

---

## 4. Frontend: Next.js + assistant-ui

### Stack

- **Framework:** Next.js 16 (App Router)
- **Chat UI library:** `@assistant-ui/react` v0.12.21 — headless primitives (no default styling enforced)
- **Markdown:** `@assistant-ui/react-markdown` + `remark-gfm`
- **Components:** shadcn/ui (Radix UI primitives + Tailwind)
- **State:** Zustand v5 (used internally by assistant-ui runtime)
- **Icons:** lucide-react

### Key Files

| File | Role |
|---|---|
| `ui/app/layout.tsx` | Root layout; wraps everything in `MyRuntimeProvider` + Google Geist fonts |
| `ui/app/MyRuntimeProvider.tsx` | Defines `ChatModelAdapter`; wires fetch to backend; provides `AssistantRuntimeProvider` |
| `ui/app/page.tsx` | Entry point; renders `<Thread />` |
| `ui/components/thread.tsx` | Full chat interface using assistant-ui primitives |
| `ui/components/model-selector.tsx` | Model dropdown (shadcn/ui + Zustand) |
| `ui/components/markdown-text.tsx` | Markdown renderer (remark-gfm) |
| `ui/components/attachment.tsx` | File upload UI (not wired to backend) |
| `ui/components/tool-fallback.tsx` | Fallback renderer for tool-call message parts |
| `ui/components/thread-list.tsx` | Thread list sidebar (imported but not rendered) |
| `ui/components/ui/` | shadcn/ui primitives: button, dialog, tooltip, avatar, collapsible, skeleton |

### Active UI Features

- Chat thread with user (blue bubble) and assistant message layouts
- Markdown rendering with GFM tables, code blocks
- Model selector dropdown: `Kyoritsu AI`, `GPT-5`, `Kyoritsu RAG`, `Claude 4.5`
- Message action bar: **copy**, **retry**, **edit** (user), **export as Markdown**
- Branch picker (conversation branching via assistant-ui)
- Suggestion buttons on welcome screen (`SuggestionPrimitive`)
- Attachment button in composer (UI only — not connected)
- Cancel button during generation (`ComposerPrimitive.Cancel`)
- Scroll-to-bottom sticky button
- Japanese welcome message: "共立RAGへようこそ"
- Japanese disclaimer footer: "AIは間違いを犯す可能性があるため、慎重に使用してください。"
- Animations: fade-in + slide-in-from-bottom via Tailwind

### assistant-ui Primitives in Use

```
ThreadPrimitive.Root / Viewport / Messages / ViewportFooter / ScrollToBottom / Suggestions
MessagePrimitive.Root / Parts / Error
ComposerPrimitive.Root / Input / Send / Cancel / AttachmentDropzone
ActionBarPrimitive.Root / Copy / Reload / Edit / ExportMarkdown
ActionBarMorePrimitive.Root / Trigger / Content / Item
BranchPickerPrimitive.Root / Previous / Next / Number / Count
SuggestionPrimitive.Trigger / Title / Description
ErrorPrimitive.Root / Message
AuiIf (conditional rendering)
useAuiState (reactive state selector)
```

---

## 5. Frontend → Backend Data Flow

```
User types in ComposerPrimitive.Input
  → MyModelAdapter.run() called by assistant-ui runtime
  → Extracts last user message: messages.filter(role='user').pop()
  → Extracts model: context.config.modelName (from ModelSelector via Zustand)
  → POST http://localhost:8000/app/v1/chat
    Body: { raw_query: string, model_name: string }
  → Await JSON response: { answers: string, citations: [...] }
  → Format citations as markdown:
    "\n\n**Citations:**\n[1] filename (folder)\n[2] ..."
  → Append to answers text
  → Return { content: [{ type: "text", text: fullText }] }
  → assistant-ui renders as AssistantMessage with MarkdownText
```

**Error handling:** On any fetch failure → returns Japanese error message to the thread (no crash).

**Backend URL:** `process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000"`

**Important:** The adapter is non-streaming — the full response is delivered after the entire pipeline completes (typically 10–30 seconds depending on HF API latency).

---

## 6. Current Gaps & Incomplete Features

### UI Gaps

| Gap | Detail |
|---|---|
| **ThreadList not rendered** | `ThreadList` is imported in `page.tsx` but commented/unused — no sidebar, no multi-thread navigation |
| **No thread persistence** | `useLocalRuntime` stores state in memory only; page refresh clears history |
| **No streaming** | Full response delivered in one shot; no progress indication during generation |
| **Citations as raw text** | Citations are appended as markdown strings, not structured UI (no expandable cards, no doc preview) |
| **Attachment not wired** | `ComposerAddAttachment` renders a button; no backend endpoint or ingest pipeline receives files |
| **Model routing is superficial** | `model_name` sent to backend but backend only branches Claude vs HF — no true per-model pipeline |
| **Metadata title** | `layout.tsx` still shows default "Create Next App" title/description |
| **No auth UI** | No login, session, or token handling in the frontend |

### Backend Gaps

| Gap | Detail |
|---|---|
| **No streaming endpoint** | Only `POST /app/v1/chat` (blocking); no SSE or WebSocket |
| **No authentication** | API is open — any caller can query |
| **API keys in plaintext** | `.env` stores `ANTHROPIC_API_KEY`, `HF_API_KEY` as plaintext strings |
| **No rate limiting** | Unlimited requests per IP/user |
| **Debug logs always on** | `logs/context.json`, `logs/reranker.json` written on every request |
| **Legacy Streamlit UI** | `app.py` still present; two frontend surfaces exist for the same backend |
| **No ingest API** | Document ingestion is a separate offline pipeline — no endpoint to upload files at runtime |

---

## 7. Key Configuration

All configuration lives in `.env` at the project root.

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(required)* | Claude API — reformulator + optional analyst |
| `HF_API_KEY` | *(required)* | Hugging Face Inference API |
| `HF_LLM_MODEL` | `Qwen/QwQ-32B-Preview` | LLM for answer generation |
| `HF_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder reranker |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local embedding service |
| `EMBEDDING_MODEL` | `bge-m3` | Ollama embedding model name |
| `CHROMA_PERSIST_DIR` | `database/chroma_db` | ChromaDB persistent storage path |
| `CHROMA_COLLECTION` | `manufacturing_chunks` | Collection name |
| `PARENT_STORE_DIR` | `database/parent_store` | JSON parent document store path |
| `VECTOR_SEARCH_K` | `10` | Number of initial retrieval candidates |
| `RERANKER_TOP_K` | `20` | Max results after reranking |
| `RERANKER_THRESHOLD` | `0.50` | Min reranker score to keep a chunk |
| `MAX_CONTEXT_TOKENS` | `28000` | Token budget for context assembly |
| `LANGFUSE_SECRET_KEY` | *(optional)* | Enables Langfuse tracing |
| `LANGFUSE_PUBLIC_KEY` | *(optional)* | Enables Langfuse tracing |
| `DEBUG_RERANKER` | *(optional)* | If set, dumps reranker scores to disk |
| `NEXT_PUBLIC_BACKEND_URL` | `http://localhost:8000` | Frontend env var for backend URL |

---

## 8. Extension Points

These are the natural integration points for new features, in order of likely priority:

### Streaming Responses
- **Backend:** Add `GET /app/v1/chat/stream` using FastAPI `StreamingResponse` + `EventSourceResponse`
- **Frontend:** Update `MyModelAdapter.run()` to use `AssistantStream` or read SSE with `ReadableStream`
- **Impact:** Eliminates the "waiting" UX problem; responses appear token-by-token

### Thread Persistence (Multi-session)
- **Backend:** Add a thread/message store (SQLite or a simple API layer)
- **Frontend:** Replace `useLocalRuntime` with `useExternalStoreRuntime` pointing to the store
- **UI:** Render `<ThreadList />` (already exists in `ui/components/thread-list.tsx`) as a sidebar
- **Impact:** Users can return to previous conversations

### Structured Citations UI
- **Approach:** Return citations as `tool_call` parts from the model adapter instead of appending as plain text
- **Frontend:** Implement a citation card component using `ToolFallback` pattern
- **Impact:** Expandable, interactive citation cards rather than a flat markdown list

### File Upload / On-demand Ingest
- **Backend:** Add `POST /app/v1/ingest` endpoint that accepts a file, runs the ingest pipeline, returns a collection ID
- **Frontend:** Wire `ComposerAddAttachment` (already in UI) to this endpoint
- **Impact:** Users can upload documents and query them within the same session

### Multi-model Routing
- **Backend:** In `api/routes.py`, extend branching logic beyond just `"Claude" in model_name`
- **Approach:** Define a model config registry; each model gets its own pipeline variant or prompt config
- **Impact:** Different "agents" (RAG, summarizer, analyst, etc.) accessible via the model selector

### Authentication
- **Backend:** Add FastAPI middleware (e.g., Bearer token or OAuth2)
- **Frontend:** Add token storage and pass `Authorization` header in `MyModelAdapter`
- **Impact:** Required before any multi-user or external deployment

### Suggestions (Dynamic)
- **Current:** `SuggestionPrimitive` is wired but suggestions are static/empty
- **Approach:** Populate via a `GET /app/v1/suggestions` endpoint based on recent queries or document topics
- **Impact:** More useful onboarding experience

---

## 9. File Map (Critical Paths)

```
rag/
├── main.py                          # FastAPI app + CORS + uvicorn
├── app.py                           # Streamlit legacy UI
├── endpoints.py                     # HF + Claude API wrappers
├── tracing.py                       # Langfuse @observe() decorator
├── architecture.md                  # Mermaid pipeline diagram
│
├── api/
│   ├── routes.py                    # POST /app/v1/chat handler
│   └── schema.py                    # ChatRequest, ChatResponse, Citation
│
├── agent/
│   ├── graph.py                     # LangGraph StateGraph definition
│   ├── state.py                     # AgentState TypedDict
│   ├── prompts.py                   # System + user prompts (Japanese)
│   └── nodes/
│       ├── query_reformulator.py    # Node 1: Claude-based query reformulation
│       ├── retriever.py             # Node 2: ChromaDB multi-query retrieval
│       ├── reranker.py              # Node 3: HF cross-encoder reranking
│       ├── context_assembler.py     # Node 4: Parent doc loading + token budget
│       ├── analyst.py               # Node 5: LLM answer generation + citations
│       └── quadrails.py             # Reusable guardrail lambdas
│
├── database/
│   ├── chroma_db/                   # ChromaDB vector index (persistent)
│   └── parent_store/                # JSON parent documents
│
├── ingest/                          # Offline document ingestion pipeline
│
└── ui/
    ├── app/
    │   ├── layout.tsx               # Root layout + MyRuntimeProvider
    │   ├── page.tsx                 # Entry point → <Thread />
    │   ├── MyRuntimeProvider.tsx    # ChatModelAdapter + AssistantRuntimeProvider
    │   └── globals.css              # Tailwind + theme variables
    ├── components/
    │   ├── thread.tsx               # Full chat UI (all primitives)
    │   ├── thread-list.tsx          # Sidebar (unused — import exists in page.tsx)
    │   ├── model-selector.tsx       # Model dropdown
    │   ├── markdown-text.tsx        # Markdown renderer
    │   ├── attachment.tsx           # File upload (UI only)
    │   ├── tool-fallback.tsx        # Tool-call message renderer
    │   └── ui/                      # shadcn/ui components
    └── package.json
```
