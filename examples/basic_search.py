#!/usr/bin/env python3
"""
Minimal example: Semantic search with rerank in ~30 lines.

Set your API key:
    export CO_API_KEY="your-cohere-api-key"

Run:
    python examples/basic_search.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import SemanticSearchPipeline

# Sample document corpus
documents = [
    "Carson City is the capital city of the American state of Nevada.",
    "The Commonwealth of the Northern Mariana Islands is a group of islands in the Pacific Ocean. Its capital is Saipan.",
    "Washington, D.C. is the capital of the United States. It is a federal district.",
    "Capital punishment has existed in the United States since before it was a country.",
    "Capitalization in English grammar is the use of a capital letter at the start of a word.",
    "Paris is the capital and most populous city of France.",
    "Berlin is the capital and largest city of Germany.",
    "Tokyo is the capital of Japan and the most populous metropolitan area in the world.",
]

# Create the pipeline
pipeline = SemanticSearchPipeline(
    embed_model="embed-english-v3.0",
    rerank_model="rerank-v3.5",
    top_k=8,
    top_n=3,
)

# Index documents
pipeline.index_documents(documents)

# Search
query = "What is the capital of the United States?"
results = pipeline.search(query)

print(f"Query: {query}\n")
for rank, result in enumerate(results, 1):
    print(f"  {rank}. [{result.relevance_score:.4f}] {result.text}")
