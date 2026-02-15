#!/usr/bin/env python3
"""
Rerank-only mode - Skip embedding and use Cohere Rerank directly.

Useful when you already have candidate documents from another retrieval
system (e.g., BM25, keyword search, or an external vector database) and
just want to rerank them for better precision.

Usage:
    python scripts/rerank_only.py --query "What causes climate change?" --documents data/sample_documents.json
    python scripts/rerank_only.py --query "deep learning" --top-n 3
    python scripts/rerank_only.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cohere

from src.reranking import CohereReranker
from src.utils.config import load_config
from src.utils.data import load_documents, save_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SAMPLE_DOCUMENTS = [
    "Python is a high-level, general-purpose programming language.",
    "Machine learning is a subset of artificial intelligence.",
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
    "Quantum computing leverages quantum mechanical phenomena.",
    "The Great Wall of China spans across nine countries.",
    "Neural networks are computing systems inspired by biological neural networks.",
    "Climate change refers to long-term shifts in temperatures and weather patterns.",
    "The Amazon Rainforest covers most of the Amazon basin of South America.",
    "DNA carries the genetic instructions for all living organisms.",
    "The Internet is a global system of interconnected computer networks.",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--query", type=str, required=True, help="The search query text",
    )
    parser.add_argument(
        "--documents", type=str, default=None,
        help="Path to a JSON file containing documents (default: built-in samples)",
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--api-key", type=str, default=None,
        help="Cohere API key (default: reads from CO_API_KEY env var)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Rerank model identifier (overrides config)",
    )
    parser.add_argument(
        "--top-n", type=int, default=None,
        help="Number of results to return (overrides config)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save results as JSON",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    # Load documents
    if args.documents:
        documents = load_documents(args.documents)
    else:
        logger.info("Using built-in sample documents (%d docs)", len(SAMPLE_DOCUMENTS))
        documents = SAMPLE_DOCUMENTS

    # Initialize reranker
    client = cohere.ClientV2(api_key=args.api_key)
    reranker = CohereReranker(
        client=client,
        model=args.model or config["reranking"]["model"],
    )

    # Rerank
    top_n = args.top_n or config["reranking"]["top_n"]
    results = reranker.rerank(
        query=args.query,
        documents=documents,
        top_n=top_n,
    )

    # Display results
    print(f"\n{'='*60}")
    print(f"Query: {args.query}")
    print(f"{'='*60}\n")

    for rank, result in enumerate(results, 1):
        print(f"  [{rank}] (score: {result.relevance_score:.4f}) [doc #{result.index}]")
        print(f"      {result.text[:120]}{'...' if len(result.text) > 120 else ''}")
        print()

    print(f"{'='*60}")
    print(f"Returned {len(results)} results")

    if args.output:
        result_dicts = [
            {
                "rank": rank,
                "index": r.index,
                "relevance_score": r.relevance_score,
                "text": r.text,
            }
            for rank, r in enumerate(results, 1)
        ]
        save_results(result_dicts, args.output)


if __name__ == "__main__":
    main()
