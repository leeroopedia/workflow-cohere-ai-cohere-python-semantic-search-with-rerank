"""
Data loading and result serialization utilities.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def load_documents(path: str) -> List[str]:
    """Load documents from a JSON file.

    Expects a JSON file containing either:
    - A list of strings: ["doc1", "doc2", ...]
    - A list of objects with a "text" field: [{"text": "doc1"}, ...]

    Args:
        path: Path to the JSON file.

    Returns:
        A list of document text strings.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is not recognized.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document file not found: {path}")

    with open(file_path) as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected a JSON array of documents")

    if not data:
        raise ValueError("Document list is empty")

    # Handle both string lists and object lists
    if isinstance(data[0], str):
        documents = data
    elif isinstance(data[0], dict) and "text" in data[0]:
        documents = [item["text"] for item in data]
    else:
        raise ValueError(
            "Expected a list of strings or objects with a 'text' field"
        )

    logger.info("Loaded %d documents from '%s'", len(documents), path)
    return documents


def save_results(results: List[Dict[str, Any]], path: str) -> None:
    """Save search results to a JSON file.

    Args:
        results: List of result dictionaries to save.
        path: Output file path.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Saved %d results to '%s'", len(results), path)
