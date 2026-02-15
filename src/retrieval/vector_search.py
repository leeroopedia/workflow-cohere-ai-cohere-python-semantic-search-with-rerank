"""
In-memory vector similarity search using cosine similarity.

Provides initial candidate retrieval by comparing a query embedding against
a set of document embeddings. In production, this would typically be replaced
by a dedicated vector database (e.g., Pinecone, Weaviate, Qdrant, or FAISS).
"""

import logging
from typing import List, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class VectorSearch:
    """In-memory vector search using cosine similarity.

    Stores document embeddings in a NumPy array and performs brute-force
    cosine similarity search. Suitable for small-to-medium corpora (up to
    ~100k documents). For larger datasets, use a dedicated vector database.

    Args:
        documents: The original document texts (kept for retrieval).
        embeddings: Corresponding embedding vectors for each document.
    """

    def __init__(self, documents: Sequence[str], embeddings: Sequence[List[float]]) -> None:
        if len(documents) != len(embeddings):
            raise ValueError(
                f"Number of documents ({len(documents)}) must match "
                f"number of embeddings ({len(embeddings)})"
            )

        self.documents = list(documents)
        self._embeddings = np.array(embeddings, dtype=np.float32)

        # Pre-compute norms for cosine similarity
        norms = np.linalg.norm(self._embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        self._normalized = self._embeddings / norms

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 25,
    ) -> List[Tuple[int, str, float]]:
        """Retrieve the top-K most similar documents to a query.

        Args:
            query_embedding: The query's embedding vector.
            top_k: Number of candidates to return. A generous value
                (e.g., 25-100) is recommended since the rerank step
                will refine the ordering.

        Returns:
            A list of (index, document_text, similarity_score) tuples,
            sorted by descending similarity score.
        """
        query_vec = np.array(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            raise ValueError("Query embedding has zero magnitude")
        query_normalized = query_vec / query_norm

        # Cosine similarity via dot product of normalized vectors
        similarities = self._normalized @ query_normalized

        # Get top-K indices
        top_k = min(top_k, len(self.documents))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = [
            (int(idx), self.documents[idx], float(similarities[idx]))
            for idx in top_indices
        ]

        logger.info(
            "Retrieved %d candidates (top score: %.4f, bottom score: %.4f)",
            len(results),
            results[0][2] if results else 0.0,
            results[-1][2] if results else 0.0,
        )

        return results
