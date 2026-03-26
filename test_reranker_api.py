import os
import requests
from dotenv import load_dotenv

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
HF_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

def test_reranker():
    url = f"https://api-inference.huggingface.co/models/{HF_RERANKER_MODEL}"
    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json",
    }
    
    query = "What is manufacturing?"
    documents = ["Manufacturing is the production of goods.", "Cooking is fun."]
    
    # Try Format A: List of pairs
    payload_a = {
        "inputs": [{"text": query, "text_pair": doc} for doc in documents]
    }
    
    # Try Format B: Dict with query and text list
    payload_b = {
        "inputs": {
            "query": query,
            "text": documents
        }
    }
    
    for name, payload in [("Format A (pairs)", payload_a), ("Format B (query/text list)", payload_b)]:
        print(f"\n--- Testing {name} ---")
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            print(f"Success! Response JSON: {response.json()}")
        except Exception as e:
            print(f"Failed: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Body: {e.response.text}")

if __name__ == "__main__":
    test_reranker()
