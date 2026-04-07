# Parent-Child Retrieval Flow

This document outlines the complete data trajectory from raw file ingestion to the final embedding and retrieval execution using a **Parent-Child RAG Architecture**.

## 1. Data Ingestion & Loading (`interception.py`)
- **Input**: Raw markdown files representing individual documents (e.g., manufacturing shedules).
- **Process**: 
  - Recursively scans the target directory for markdown files.
  - Generates a unique `source_doc_id` for each file.
  - Extracts path-based metadata (`year`, `quarter`, `document_type`, etc.).
  - Saves the structured data in `loaded_documents.json`.

## 2. Parent-Child Chunking (`text_splitter.py`)
- **Process**:
  - **Parents**: Splits the documents by Markdown headers into large contextual sections. Assigns a unique `doc_id` to each section. Saves these large chunks to `parent_chunks.json`.
  - **Children**: Further splits the large header sections into smaller, more granular chunks. Crucially, tables are preserved entirely so their structure is not broken. Each child chunk inherits its parent's exact metadata and is explicitly assigned a `parent_id` matching its parent's `doc_id`. Saves these precise chunks to `child_chunks.json`.

## 3. Database Storage Strategy (`chroma_client.py`)
To maximize the balance between precise matching and broad context retrieval, we branch our storage into two distinct databases:

### A. Vector Store (ChromaDB)
- **What it stores**: ONLY the **Child** chunks.
- **Why**: We want the semantic search to be highly precise. Small chunks and atomic tables ensure that a user querying for "Action plan for May 10th" hits the exact row or sentence referring to it, rather than getting diluted in an embedding containing an entire document page.
- **Mechanism**: Calculates embeddings for the child chunks and stories their metadata (including `parent_id`). To satisfy LangChain's `MultiVectorRetriever`, the `parent_id` metadata value is assigned to the key expected by the Retriever (`doc_id`).

### B. Document Store (Local KV Store / ByteStore)
- **What it stores**: ONLY the **Parent** chunks.
- **Why**: Once a small child chunk is found via semantic search in ChromaDB, the language model (LLM) needs broader context to give a high-quality answer. The retriever will map the semantic hit (the child) to its parent document inside the KV store.
- **Mechanism**: The parent documents are saved raw (without embeddings) using their `doc_id` as the primary key.

## 4. Retrieval Execution
1. **Query**: The user asks a question.
2. **Embedding**: The question is embedded using the same embedding model.
3. **Similarity Search**: ChromaDB searches the **Child** vector space and finds highly precise chunk matches.
4. **Resolution**: Instead of returning the child chunks to the LLM, the `MultiVectorRetriever` extracts the `doc_id` from those children, navigates to the **Document Store**, and fetches the massive **Parent** documents.
5. **Generation**: The LLM receives the full context of the Parent items to generate the final synthetic answer.
