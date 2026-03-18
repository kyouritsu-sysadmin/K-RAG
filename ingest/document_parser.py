import os
import json
from pathlib import Path
from markitdown import MarkItDown
from unstructured.partition.xlsx import partition_xlsx

class DocumentConverter:
    def __init__(self, output_dir=None):
        # Default output directory is 'results' inside the 'ingest' directory
        if output_dir is None:
            self.output_dir = Path(__file__).parent / "results"
        else:
            self.output_dir = Path(output_dir)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.md = MarkItDown(enable_plugins=False) # Set to True to enable plugins

    def convert_file(self, file_path, base_dir=None):
        """Converts a single file to Markdown."""
        file_path = Path(file_path)
        
        # Determine relative path to maintain folder structure
        if base_dir:
            try:
                rel_path = file_path.relative_to(Path(base_dir))
            except ValueError:
                rel_path = Path(file_path.name)
        else:
            rel_path = Path(file_path.name)
            
        # Change extension to .md
        out_rel_path = rel_path.with_suffix('.md')
        out_path = self.output_dir / out_rel_path
        
        # Ensure output directory exists
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Processing: {file_path}")
        try:
            result = self.md.convert(str(file_path))
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(result.text_content)
            print(f"  -> Saved: {out_path}")
        except Exception as e:
            print(f"  -> Failed: {e}")

    def process(self, source_path):
        """Process a source path (file or directory)."""
        source_path = Path(source_path)
        
        if not source_path.exists():
            print(f"Error: Path does not exist - {source_path}")
            return
            
        print(f"Starting conversion for: {source_path}")
        if source_path.is_file():
            self.convert_file(source_path)
        elif source_path.is_dir():
            for root, _, files in os.walk(source_path):
                for file in files:
                    file_path = Path(root) / file
                    self.convert_file(file_path, base_dir=source_path)
        else:
            print(f"Error: Invalid path type - {source_path}")

if __name__ == "__main__":
    # Example usage:
    # source = "C:\\Users\\9028\\Kyoritsu\\Projects\\MultiAgentic RAG\\rag\\data\\2024\\★01-2024年度-各課アクションプラン-2024年6月4日5日開催-2024年5月度"
    source = "C:\\Users\\9028\\Kyoritsu\\Projects\\MultiAgentic RAG\\rag\\data\\2023\\★12-2023年度-各課アクションプラン-2024年5月10日開催-2023年4月度"
    # Process a directory or file
    converter = DocumentConverter()
    converter.process(source)