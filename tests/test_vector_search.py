"""Tests for the in-memory vector search module."""

import pytest

from src.retrieval.vector_search import VectorSearch


def test_search_returns_correct_number_of_results():
    """Top-K parameter limits the number of results."""
    documents = ["doc a", "doc b", "doc c", "doc d"]
    # Simple 2D embeddings
    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.7, 0.7],
        [-1.0, 0.0],
    ]
    index = VectorSearch(documents, embeddings)
    results = index.search([1.0, 0.0], top_k=2)
    assert len(results) == 2


def test_search_returns_most_similar_first():
    """The most similar document should be first."""
    documents = ["exact match", "orthogonal", "opposite"]
    embeddings = [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ]
    index = VectorSearch(documents, embeddings)
    results = index.search([1.0, 0.0], top_k=3)

    assert results[0][1] == "exact match"
    assert results[0][2] == pytest.approx(1.0, abs=1e-6)
    assert results[-1][1] == "opposite"


def test_search_mismatched_lengths_raises():
    """Documents and embeddings must have the same length."""
    with pytest.raises(ValueError, match="must match"):
        VectorSearch(["a", "b"], [[1.0], [2.0], [3.0]])


def test_search_top_k_exceeds_corpus():
    """Top-K larger than corpus returns all documents."""
    documents = ["a", "b"]
    embeddings = [[1.0, 0.0], [0.0, 1.0]]
    index = VectorSearch(documents, embeddings)
    results = index.search([1.0, 0.0], top_k=100)
    assert len(results) == 2
