"""
Reranking using the Cohere Rerank API.

Takes candidate documents from initial retrieval and cross-encodes each
query-document pair to produce precision-ranked results with relevance scores.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence

import cohere

logger = logging.getLogger(__name__)


@dataclass
class RankedResult:
    """A single reranked search result.

    Attributes:
        index: Position in the original candidate list.
        text: The document text.
        relevance_score: Score between 0 and 1 (higher = more relevant).
    """

    index: int
    text: str
    relevance_score: float


class CohereReranker:
    """Reranks search candidates using the Cohere Rerank API.

    The Rerank model cross-encodes each query-document pair to compute a
    relevance score, providing more accurate ranking than embedding similarity
    alone. It works with raw text - no pre-embedding required.

    Args:
        client: An initialized Cohere ClientV2 instance (for v2 rerank)
            or a Client instance (for v1 rerank).
        model: The rerank model identifier (e.g., "rerank-v3.5").
    """

    def __init__(
        self,
        client: cohere.ClientV2,
        model: str = "rerank-v3.5",
    ) -> None:
        self.client = client
        self.model = model

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: Optional[int] = None,
        max_tokens_per_doc: Optional[int] = None,
    ) -> List[RankedResult]:
        """Rerank candidate documents by relevance to a query.

        Args:
            query: The search query text.
            documents: Candidate document texts to rerank.
            top_n: Maximum number of results to return. If None, returns
                all documents reranked.
            max_tokens_per_doc: Maximum tokens per document (default: 4096).
                Long documents are truncated to this limit.

        Returns:
            A list of RankedResult objects sorted by descending relevance score.

        Raises:
            cohere.ApiError: If the Cohere API returns an error.
            ValueError: If documents is empty.
        """
        if not documents:
            raise ValueError("documents must be a non-empty sequence")

        logger.info(
            "Reranking %d candidates with model '%s' (top_n=%s)",
            len(documents),
            self.model,
            top_n,
        )

        kwargs = {
            "model": self.model,
            "query": query,
            "documents": list(documents),
        }
        if top_n is not None:
            kwargs["top_n"] = top_n
        if max_tokens_per_doc is not None:
            kwargs["max_tokens_per_doc"] = max_tokens_per_doc

        response = self.client.rerank(**kwargs)

        results = [
            RankedResult(
                index=item.index,
                text=documents[item.index],
                relevance_score=item.relevance_score,
            )
            for item in response.results
        ]

        logger.info(
            "Reranking complete. Top score: %.4f",
            results[0].relevance_score if results else 0.0,
        )

        return results
