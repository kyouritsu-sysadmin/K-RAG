import uuid
import json
import pandas as pd
from io import StringIO
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

INPUT_JSON = "loaded_documents.json"
OUTPUT_PARENTS_JSON = "parent_chunks.json"
OUTPUT_CHILDREN_JSON = "child_chunks.json"

def load_docs_from_json(filepath):
    """Reconstructs LangChain Document objects from your JSON file."""
    print(f"Loading documents from {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
        
    documents = [Document(page_content=item["page_content"], metadata=item["metadata"]) for item in json_data]
    return documents

def split_and_create_parents(documents):
    """Splits by markdown headers AND assigns a unique Parent ID to each section."""
    print("Creating Parent Documents...")
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "header_1"), 
            ("##", "header_2"), 
            ("###", "header_3")
        ]
    )
    
    parent_docs = []
    
    for doc in documents:
        # Split document by headers
        splits = markdown_splitter.split_text(doc.page_content)
        
        for split in splits:
            # Generate a unique ID for this specific section (The Parent)
            parent_id = str(uuid.uuid4())
            
            # Combine original metadata, added headers, and the new parent_id
            combined_metadata = {**doc.metadata, **split.metadata}
            combined_metadata["doc_id"] = parent_id
            
            # Additional structural metadata adjustments
            if "source" in combined_metadata:
                combined_metadata["source_path"] = combined_metadata.pop("source")
                
            # Optionally infer "department" from folder names if specific business logic applies
            # For now, we retain inherited metadata from the interception dataloader.
            
            split.metadata = combined_metadata
            parent_docs.append(split)
            
    return parent_docs

def extract_tables_and_text(page_content):
    """
    Separates a markdown section into text blocks and table blocks.
    Instead of heavily serializing tables and losing data, we 
    just retain the original markdown representation for LLM reading.
    """
    lines = page_content.split('\n')
    blocks = []
    
    current_block = []
    in_table = False
    
    for line in lines:
        is_table_row = line.strip().startswith('|') and line.strip().endswith('|')
        
        if is_table_row and not in_table:
            # Transition from text to table
            if current_block:
                blocks.append({"type": "text", "content": "\n".join(current_block).strip()})
                current_block = []
            in_table = True
            
        elif not is_table_row and in_table:
            # Transition from table to text
            if current_block:
                blocks.append({"type": "table", "content": "\n".join(current_block).strip()})
                current_block = []
            in_table = False
            
        current_block.append(line)
        
    # Append the last block
    if current_block:
        block_type = "table" if in_table else "text"
        blocks.append({"type": block_type, "content": "\n".join(current_block).strip()})
        
    # Filter out empty blocks
    return [b for b in blocks if b["content"]]

def split_markdown_table(table_string, max_length=3000):
    """Safely partitions a massive markdown table into smaller sub-tables by repeating the header."""
    lines = table_string.strip().split('\n')
    if len(lines) < 3: 
        return [table_string]

    header = lines[0]
    separator = lines[1]
    rows = lines[2:]

    chunks = []
    current_chunk_lines = [header, separator]
    current_length = len(header) + len(separator) + 2

    for row in rows:
        row_len = len(row) + 1
        if current_length + row_len > max_length and len(current_chunk_lines) > 2:
            # Chunk is hitting length limit; export what we have
            chunks.append('\n'.join(current_chunk_lines))
            # Start fresh with the reused header
            current_chunk_lines = [header, separator, row]
            current_length = len(header) + len(separator) + 2 + row_len
        else:
            current_chunk_lines.append(row)
            current_length += row_len

    if len(current_chunk_lines) > 2:
        chunks.append('\n'.join(current_chunk_lines))

    return chunks

def build_context_prefix(metadata):
    """
    Builds a semantic context prefix from metadata so that every embedded chunk
    carries department/file identity. This is critical for distinguishing chunks
    from different departments that share identical table headers.
    
    Example output:
      [共立電機製作所 営業部 | セクション: 受注累計グラフ]
    """
    parts = []
    
    # Extract department from folder_directory (e.g. "results/共立電照" -> "共立電照")
    folder = metadata.get("folder_directory", "")
    if folder:
        # Take the deepest meaningful folder name
        folder_parts = [p for p in folder.replace("\\", "/").split("/") if p and p != "results"]
        if folder_parts:
            parts.extend(folder_parts)
    
    # Extract document name from file_name (strip extension and date suffixes)
    file_name = metadata.get("file_name", "")
    if file_name:
        # Remove .md extension and clean up
        clean_name = file_name.replace(".md", "")
        parts.append(clean_name)
    
    # Add section headers if available
    section_parts = []
    for h in ["header_1", "header_2", "header_3"]:
        val = metadata.get(h)
        if val:
            section_parts.append(val)
    
    prefix = " / ".join(parts) if parts else "不明"
    if section_parts:
        prefix += " | セクション: " + " > ".join(section_parts)
    
    return f"[{prefix}]\n"


def create_children_from_parents(parent_docs):
    """
    Creates smaller Child Documents linked to their Parent.
    We chunk text into smaller windows, and we preserve tables as atomic children.
    Every child chunk is prefixed with department/file context for better embeddings.
    """
    print("Creating linked Child Documents...")
    
    # Text splitter for standard prose inside the section
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    
    child_docs = []
    total_chunk_index = 0
    
    for parent in parent_docs:
        parent_id = parent.metadata.get("doc_id")
        context_prefix = build_context_prefix(parent.metadata)
        
        # Parse blocks of text and tables
        blocks = extract_tables_and_text(parent.page_content)
        
        for block in blocks:
            if block["type"] == "text":
                # Further split text blocks using recursive character splitting
                text_chunks = text_splitter.split_text(block["content"])
                
                for chunk in text_chunks:
                    total_chunk_index += 1
                    child_metadata = parent.metadata.copy()
                    child_metadata["parent_id"] = parent_id
                    child_metadata["chunk_index"] = total_chunk_index
                    child_metadata.pop("doc_id", None)
                    
                    # Prepend context so embeddings carry department identity
                    enriched_content = context_prefix + chunk
                    child_docs.append(Document(page_content=enriched_content, metadata=child_metadata))
                    
            elif block["type"] == "table":
                # Safely slice massive tables to avoid 8k context size limits
                table_chunks = split_markdown_table(block["content"])
                
                for partial_table in table_chunks:
                    total_chunk_index += 1
                    child_metadata = parent.metadata.copy()
                    child_metadata["parent_id"] = parent_id
                    child_metadata["chunk_index"] = total_chunk_index
                    child_metadata["is_table"] = True
                    child_metadata.pop("doc_id", None)
                    
                    # Prepend context so embeddings carry department identity
                    enriched_content = context_prefix + partial_table
                    child_docs.append(Document(page_content=enriched_content, metadata=child_metadata))
                    
    return child_docs

def save_docs_to_json(documents, output_filepath):
    """Saves chunks to JSON."""
    docs_dict_list = [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in documents]
    with open(output_filepath, 'w', encoding='utf-8') as f:
        json.dump(docs_dict_list, f, ensure_ascii=False, indent=4)
    print(f"Successfully saved {len(documents)} chunks to {output_filepath}")

# --- Execution ---
if __name__ == "__main__":
    # 1. Load the raw JSON
    raw_documents = load_docs_from_json(INPUT_JSON)
    
    # 2. Split into broad conceptual Parents by Markdown Headers
    parent_documents = split_and_create_parents(raw_documents)
    
    # 3. Chunk into structural Children referencing the parent
    child_documents = create_children_from_parents(parent_documents)
    
    # 4. Save Outputs independently
    save_docs_to_json(parent_documents, OUTPUT_PARENTS_JSON)
    save_docs_to_json(child_documents, OUTPUT_CHILDREN_JSON)
    
    print("\n--- Verification: Example Parent Chunk ---")
    if parent_documents:
        print(f"Metadata: {parent_documents[0].metadata}")
        
    print("\n--- Verification: Example Child Chunk ---")
    if child_documents:
        print(f"Metadata: {child_documents[0].metadata}")