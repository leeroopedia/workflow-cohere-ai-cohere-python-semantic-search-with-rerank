"""
Document and query embedding using the Cohere Embed API.

Generates vector embeddings for both documents (with input_type="search_document")
and queries (with input_type="search_query"). Uses asymmetric embedding types
trained to optimize retrieval performance.
"""

import logging
from typing import List, Optional, Sequence

import cohere

logger = logging.getLogger(__name__)


class DocumentEmbedder:
    """Generates embeddings for documents and queries using the Cohere Embed API.

    The Cohere SDK handles automatic batching (96 texts per batch) and parallel
    execution internally, so large corpora are supported without manual chunking.

    Args:
        client: An initialized Cohere Client instance.
        model: The embedding model identifier (e.g., "embed-english-v3.0").
    """

    def __init__(self, client: cohere.Client, model: str = "embed-english-v3.0") -> None:
        self.client = client
        self.model = model

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Generate embeddings for a corpus of documents.

        Uses input_type="search_document" which is required for documents that
        will be indexed and searched against.

        Args:
            texts: The document texts to embed.

        Returns:
            A list of embedding vectors, one per document.

        Raises:
            cohere.ApiError: If the Cohere API returns an error.
            ValueError: If texts is empty.
        """
        if not texts:
            raise ValueError("texts must be a non-empty sequence of strings")

        logger.info("Embedding %d documents with model '%s'", len(texts), self.model)

        response = self.client.embed(
            texts=list(texts),
            model=self.model,
            input_type="search_document",
        )

        embeddings = response.embeddings
        logger.info("Generated %d document embeddings", len(embeddings))
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        """Generate an embedding for a single search query.

        Uses input_type="search_query" which is required for query texts.
        The query and document embeddings must use the same model for
        meaningful similarity comparison.

        Args:
            query: The search query text.

        Returns:
            The embedding vector for the query.

        Raises:
            cohere.ApiError: If the Cohere API returns an error.
            ValueError: If query is empty.
        """
        if not query.strip():
            raise ValueError("query must be a non-empty string")

        logger.debug("Embedding query: '%s'", query[:80])

        response = self.client.embed(
            texts=[query],
            model=self.model,
            input_type="search_query",
        )

        return response.embeddings[0]
