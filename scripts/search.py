#!/usr/bin/env python3
"""
Semantic Search with Rerank - Main entry point.

Runs the full two-stage retrieval pipeline: embed documents, retrieve
candidates via cosine similarity, and rerank with Cohere's Rerank API.

Usage:
    python scripts/search.py --query "What is the capital of France?"
    python scripts/search.py --query "machine learning" --documents data/sample_documents.json
    python scripts/search.py --query "climate change" --config config/default.yaml
    python scripts/search.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import SemanticSearchPipeline
from src.utils.config import load_config
from src.utils.data import load_documents, save_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Built-in sample documents for quick testing
SAMPLE_DOCUMENTS = [
    "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation.",
    "Machine learning is a subset of artificial intelligence that focuses on building systems that learn from data to improve their performance on a specific task.",
    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel.",
    "Quantum computing leverages quantum mechanical phenomena such as superposition and entanglement to perform computation.",
    "The Great Wall of China is a series of fortifications that were built across the historical northern borders of ancient Chinese states.",
    "Neural networks are computing systems inspired by biological neural networks that constitute animal brains.",
    "Climate change refers to long-term shifts in temperatures and weather patterns, mainly caused by human activities since the 1800s.",
    "The Amazon Rainforest covers most of the Amazon basin of South America and spans across nine countries.",
    "Relativity is a theory by Albert Einstein which describes the relationship between space, time, and gravity.",
    "DNA (deoxyribonucleic acid) is a molecule that carries the genetic instructions used in the growth and development of all living organisms.",
    "The stock market refers to public markets that exist for issuing, buying, and selling stocks that trade on a stock exchange.",
    "Photosynthesis is the process used by plants to convert light energy into chemical energy that can be stored for later use.",
    "The Internet is a global system of interconnected computer networks that uses the TCP/IP protocol suite to communicate.",
    "Black holes are regions of spacetime where gravity is so strong that nothing, not even light, can escape from inside.",
    "The Renaissance was a period of cultural, artistic, and intellectual rebirth in Europe that began in Italy in the 14th century.",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="The search query text",
    )
    parser.add_argument(
        "--documents",
        type=str,
        default=None,
        help="Path to a JSON file containing documents (default: uses built-in samples)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Cohere API key (default: reads from CO_API_KEY env var)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of candidates for initial retrieval (overrides config)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Number of final results after reranking (overrides config)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results as JSON",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Load documents
    if args.documents:
        documents = load_documents(args.documents)
    else:
        logger.info("Using built-in sample documents (%d docs)", len(SAMPLE_DOCUMENTS))
        documents = SAMPLE_DOCUMENTS

    # Build pipeline with config (CLI args override config values)
    pipeline = SemanticSearchPipeline(
        api_key=args.api_key,
        embed_model=config["embedding"]["model"],
        rerank_model=config["reranking"]["model"],
        top_k=args.top_k or config["retrieval"]["top_k"],
        top_n=args.top_n or config["reranking"]["top_n"],
        max_tokens_per_doc=config["reranking"]["max_tokens_per_doc"],
    )

    # Index documents
    pipeline.index_documents(documents)

    # Run search
    logger.info("Searching for: '%s'", args.query)
    results = pipeline.search(args.query)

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

    # Save results if requested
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
