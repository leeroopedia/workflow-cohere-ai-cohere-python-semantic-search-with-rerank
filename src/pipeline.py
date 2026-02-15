"""
Semantic Search with Rerank pipeline.

Orchestrates the full two-stage retrieval workflow:
1. Embed documents and query using Cohere Embed API
2. Perform initial vector similarity retrieval
3. Rerank candidates using Cohere Rerank API
"""

import logging
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence

import cohere

from .embedding import DocumentEmbedder
from .reranking import CohereReranker, RankedResult
from .retrieval import VectorSearch

logger = logging.getLogger(__name__)


class SemanticSearchPipeline:
    """Two-stage semantic search pipeline with embedding retrieval and reranking.

    Stage 1: Embed documents and query, then retrieve top-K candidates
    via cosine similarity.

    Stage 2: Rerank the candidates using Cohere's cross-encoder rerank
    model for precision ordering.

    Args:
        api_key: Cohere API key. If None, reads from CO_API_KEY or
            COHERE_API_KEY environment variables.
        embed_model: Embedding model identifier.
        rerank_model: Rerank model identifier.
        top_k: Number of candidates for initial retrieval.
        top_n: Number of final results after reranking.
        max_tokens_per_doc: Maximum tokens per document for reranking.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        embed_model: str = "embed-english-v3.0",
        rerank_model: str = "rerank-v3.5",
        top_k: int = 25,
        top_n: int = 5,
        max_tokens_per_doc: int = 4096,
    ) -> None:
        self._client = cohere.Client(api_key=api_key)
        self._client_v2 = cohere.ClientV2(api_key=api_key)

        self.embedder = DocumentEmbedder(self._client, model=embed_model)
        self.reranker = CohereReranker(self._client_v2, model=rerank_model)

        self.top_k = top_k
        self.top_n = top_n
        self.max_tokens_per_doc = max_tokens_per_doc

        self._index: Optional[VectorSearch] = None

    def index_documents(self, documents: Sequence[str]) -> None:
        """Embed and index a corpus of documents for search.

        Args:
            documents: The document texts to index.
        """
        logger.info("Indexing %d documents...", len(documents))
        embeddings = self.embedder.embed_documents(documents)
        self._index = VectorSearch(documents, embeddings)
        logger.info("Indexing complete")

    def search(self, query: str) -> List[RankedResult]:
        """Run the full two-stage search pipeline.

        1. Embed the query
        2. Retrieve top-K candidates via cosine similarity
        3. Rerank candidates for precision ordering

        Args:
            query: The search query text.

        Returns:
            A list of RankedResult objects sorted by relevance.

        Raises:
            RuntimeError: If documents have not been indexed yet.
        """
        if self._index is None:
            raise RuntimeError(
                "No documents indexed. Call index_documents() first."
            )

        # Stage 1: Embed query and retrieve candidates
        logger.info("Stage 1: Embedding query and retrieving candidates")
        query_embedding = self.embedder.embed_query(query)
        candidates = self._index.search(query_embedding, top_k=self.top_k)
        candidate_texts = [text for _, text, _ in candidates]

        # Stage 2: Rerank candidates
        logger.info("Stage 2: Reranking %d candidates", len(candidate_texts))
        results = self.reranker.rerank(
            query=query,
            documents=candidate_texts,
            top_n=self.top_n,
            max_tokens_per_doc=self.max_tokens_per_doc,
        )

        # Map reranker indices back to original document indices
        for result in results:
            original_idx = candidates[result.index][0]
            result.index = original_idx

        return results

    def search_to_dicts(self, query: str) -> List[Dict[str, Any]]:
        """Run search and return results as dictionaries.

        Convenience method for serialization.

        Args:
            query: The search query text.

        Returns:
            A list of result dictionaries with index, text, and relevance_score.
        """
        return [asdict(r) for r in self.search(query)]
