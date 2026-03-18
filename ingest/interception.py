import os
import re
import json
import uuid
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# Define the root path to your manufacturing data directory
# The markdown files are processed and outputted to the 'results' folder inside 'ingest'.
DATA_DIRECTORY = "./results"
REGISTRY_FILE = "./pipeline_registry.json"

class CustomMarkdownLoader:
    def __init__(self, directory_path, registry_path=REGISTRY_FILE):
        self.directory_path = directory_path
        self.registry_path = registry_path
        
    def extract_metadata(self, file_path_str):
        """
        Extracts metadata from the file path based on the assumed structure:
        data/YYYY/Q#/document_type.md
        """
        path = Path(file_path_str)
        # Normalize the path to forward slashes for easier matching
        normalized_path = path.as_posix()
        
        metadata = {
            "source": normalized_path,
            "file_name": path.name,
            "folder_directory": path.parent.as_posix(),
            "document_type": path.stem
        }
        
        # Try to extract year and quarter from the path
        # Assuming folder names might be '2026', '2024' etc., and 'Q1', 'Q2', 'Q3', 'Q4'
        year_match = re.search(r'/(\d{4})/', normalized_path)
        if year_match:
            metadata["year"] = int(year_match.group(1))

        # Look for Q1, Q2, Q3, Q4 preceded or followed by a slash or underscore
        quarter_match = re.search(r'/(Q[1-4])/', normalized_path, re.IGNORECASE)
        if quarter_match:
            metadata["quarter"] = quarter_match.group(1).upper()
            
        return metadata

    def load(self):
        """
        Recursively loads all markdown files from the directory 
        and preserves their file paths and custom extracted metadata.
        """
        print(f"Scanning directory: {self.directory_path} for Markdown files...")
        
        # Load registry of already processed files
        processed_files = set()
        if os.path.exists(self.registry_path):
            with open(self.registry_path, 'r', encoding='utf-8') as f:
                processed_files = set(json.load(f))
                
        # Initialize the loader
        # Use loader_kwargs to explicitly specify utf-8 encoding for the TextLoader
        loader = DirectoryLoader(
            self.directory_path, 
            glob="**/*.md", 
            loader_cls=TextLoader,
            loader_kwargs={'autodetect_encoding': True, 'encoding': 'utf-8'},
            show_progress=True
        )
        
        # Execute the load
        all_docs = loader.load()
        
        new_docs = []
        newly_processed_paths = []
        
        # Enrich the metadata map for every Document object
        for doc in all_docs:
            # The original TextLoader puts the absolute (or relative) path in 'source'
            original_source = doc.metadata.get("source", "")
            
            # Skip if already processed in a previous pipeline run
            if original_source in processed_files:
                continue
                
            if original_source:
                custom_metadata = self.extract_metadata(original_source)
                
                # Assign a root-level File ID
                custom_metadata["source_doc_id"] = str(uuid.uuid4())
                
                # Merge custom metadata into the document's metadata
                doc.metadata.update(custom_metadata)
                
                new_docs.append(doc)
                newly_processed_paths.append(original_source)
                
        # Update registry
        if newly_processed_paths:
            processed_files.update(newly_processed_paths)
            with open(self.registry_path, 'w', encoding='utf-8') as f:
                json.dump(list(processed_files), f, ensure_ascii=False, indent=4)
                
        return new_docs

def load_markdown_files(directory_path=DATA_DIRECTORY):
    """Convenience function to initiate the loading process."""
    loader = CustomMarkdownLoader(directory_path)
    return loader.load()

# --- Execution ---
if __name__ == "__main__":
    # Ensure the directory exists before running
    if not os.path.exists(DATA_DIRECTORY):
        print(f"Error: Directory '{DATA_DIRECTORY}' not found. Please create it and add your .md files.")
    else:
        documents = load_markdown_files(DATA_DIRECTORY)
        
        if documents:
            print(f"\nSuccessfully loaded {len(documents)} markdown files.")
            
            # Print the first document to verify the metadata was captured correctly
            print("\n--- Verification: First Document ---")
            print(f"Metadata (Crucial for filtering): {documents[0].metadata}")
            
            # Print a snippet of the content to ensure tables/text loaded properly
            print("\nContent Preview:")
            print(f"{documents[0].page_content[:250]}...\n")
            
            # Save the documents to a JSON file
            output_file = "loaded_documents.json"
            
            # Convert LangChain Document objects to dictionaries
            docs_dict_list = [
                {
                    "page_content": doc.page_content,
                    "metadata": doc.metadata
                }
                for doc in documents
            ]
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(docs_dict_list, f, ensure_ascii=False, indent=4)
                
            print(f"Successfully saved {len(documents)} documents to {output_file}")
            
        else:
            print("\nNo markdown files were found in the directory.")
