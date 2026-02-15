# Semantic Search with Rerank

> Two-stage retrieval pipeline using Cohere embeddings for initial search and the Rerank API for precision re-ordering.

## Overview

### What is this?

A search pipeline that finds the most relevant documents for a query in two stages. First, it converts documents and queries into numerical vectors (embeddings) and finds rough matches using similarity. Then, it applies a specialized re-ranking model that reads each candidate document alongside the query to produce a more accurate relevance ordering.

### Why use this?

Vector similarity search is fast but approximate -- it can miss nuanced relevance. The rerank step acts as a precision layer: it cross-encodes each query-document pair to catch relevance that pure embedding similarity misses. This two-stage approach gives you the speed of vector search with the accuracy of cross-encoder models.

### When to use this?

Use this workflow when building:

- **Search systems** that need high-precision results over a document corpus
- **RAG (Retrieval-Augmented Generation)** pipelines that feed retrieved context to an LLM
- **Question-answering systems** where finding the right passage matters
- **Any retrieval system** where you have candidates from any source (vector search, BM25, keyword search) and want to improve ranking quality

**Example use cases:**
- Internal knowledge base search
- Customer support document retrieval
- Academic paper search
- Product catalog search with natural language queries

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Cohere API key](https://dashboard.cohere.com/api-keys)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-cohere-ai-cohere-python-semantic-search-with-rerank.git
cd workflow-cohere-ai-cohere-python-semantic-search-with-rerank
pip install -r requirements.txt
```

### Set your API key

```bash
export CO_API_KEY="your-cohere-api-key"
```

### Basic Usage

```bash
# Search with built-in sample documents
python scripts/search.py --query "What causes climate change?"

# Rerank-only mode (skip embedding, just rerank provided documents)
python scripts/rerank_only.py --query "machine learning" --top-n 3

# Search your own documents
python scripts/search.py --query "your query" --documents path/to/docs.json
```

---

## Project Structure

```
workflow-cohere-ai-cohere-python-semantic-search-with-rerank/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Pipeline configuration (models, top-K, top-N)
├── src/
│   ├── __init__.py
│   ├── pipeline.py             # Orchestrates the full two-stage pipeline
│   ├── embedding/
│   │   ├── __init__.py
│   │   └── embedder.py         # Document & query embedding via Cohere Embed API
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── vector_search.py    # In-memory cosine similarity search
│   ├── reranking/
│   │   ├── __init__.py
│   │   └── reranker.py         # Cohere Rerank API wrapper
│   └── utils/
│       ├── __init__.py
│       ├── config.py           # YAML config loading
│       └── data.py             # Document loading and result serialization
├── scripts/
│   ├── search.py               # Full pipeline entry point
│   └── rerank_only.py          # Rerank-only entry point
├── examples/
│   └── basic_search.py         # Minimal working example
└── tests/
    └── test_vector_search.py   # Unit tests for vector search
```

**Why this structure?** The pipeline has three distinct stages (embed, retrieve, rerank) that map naturally to separate modules. Each can be used independently -- you might only need the reranker if you already have a vector database, or you might want to swap in a different retrieval backend.

---

## Configuration

All parameters can be set via `config/default.yaml` or overridden with CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `embedding.model` | Cohere embedding model | `embed-english-v3.0` |
| `retrieval.top_k` | Candidates for initial retrieval | `25` |
| `reranking.model` | Cohere rerank model | `rerank-v3.5` |
| `reranking.top_n` | Final results after reranking | `5` |
| `reranking.max_tokens_per_doc` | Max tokens per document | `4096` |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `CO_API_KEY` | Cohere API key (preferred) |
| `COHERE_API_KEY` | Cohere API key (fallback) |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Index your documents

Provide documents as a JSON file -- either a list of strings or a list of objects with a `"text"` field:

```json
["Document one text...", "Document two text...", "Document three text..."]
```

or:

```json
[{"text": "Document one text..."}, {"text": "Document two text..."}]
```

#### 2. Run a search

```bash
python scripts/search.py \
    --query "What is quantum computing?" \
    --documents data/my_docs.json \
    --top-k 50 \
    --top-n 10 \
    --output results.json
```

#### 3. Rerank-only mode

If you already have candidate documents from another source (BM25, keyword search, external vector DB), use the rerank-only script:

```bash
python scripts/rerank_only.py \
    --query "deep learning applications" \
    --documents data/candidates.json \
    --model rerank-v3.5 \
    --top-n 5
```

### Programmatic Usage

```python
from src.pipeline import SemanticSearchPipeline

pipeline = SemanticSearchPipeline(
    embed_model="embed-english-v3.0",
    rerank_model="rerank-v3.5",
    top_k=25,
    top_n=5,
)

documents = ["doc 1...", "doc 2...", "doc 3..."]
pipeline.index_documents(documents)

results = pipeline.search("your query")
for r in results:
    print(f"[{r.relevance_score:.4f}] {r.text}")
```

### CLI Options

```
python scripts/search.py --help

  --query           Search query text (required)
  --documents       Path to JSON document file (default: built-in samples)
  --config          Path to YAML config (default: config/default.yaml)
  --api-key         Cohere API key (default: CO_API_KEY env var)
  --top-k           Initial retrieval candidates (overrides config)
  --top-n           Final results count (overrides config)
  --output          Save results to JSON file
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

The codebase uses type hints throughout. Format with:

```bash
pip install black
black src/ scripts/ tests/
```

---

## How It Works

```
┌──────────────────────────────────────────────────────────────┐
│                    STAGE 1: RETRIEVAL                         │
│                                                              │
│  Documents ──→ [Cohere Embed API] ──→ Document Embeddings    │
│                (input_type=search_document)        │         │
│                                                    ▼         │
│  Query ──→ [Cohere Embed API] ──→ Query Embedding ──→ Cosine │
│            (input_type=search_query)            Similarity    │
│                                                    │         │
│                                          Top-K Candidates    │
└──────────────────────────────────────────────┬───────────────┘
                                               │
                                               ▼
┌──────────────────────────────────────────────────────────────┐
│                    STAGE 2: RERANKING                         │
│                                                              │
│  Query + Candidates ──→ [Cohere Rerank API] ──→ Ranked List  │
│                         (cross-encoder)     with Relevance   │
│                                             Scores (0-1)     │
└──────────────────────────────────────────────────────────────┘
```

The embedding model maps text to vectors for fast approximate matching. The rerank model reads each query-document pair together (cross-encoding) for more accurate relevance scoring. This combination delivers both speed and precision.

---

## References

- [Cohere Python SDK](https://github.com/cohere-ai/cohere-python)
- [Cohere Embed API Documentation](https://docs.cohere.com/reference/embed)
- [Cohere Rerank API Documentation](https://docs.cohere.com/docs/reranking)
- [Cohere API Key Dashboard](https://dashboard.cohere.com/api-keys)

---

## License

MIT
