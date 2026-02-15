"""
Configuration loading utilities.

Reads YAML configuration files and provides default values for all
pipeline parameters.
"""

import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Default configuration values
DEFAULTS: Dict[str, Any] = {
    "embedding": {
        "model": "embed-english-v3.0",
        "input_type_document": "search_document",
        "input_type_query": "search_query",
        "batch_size": 96,
    },
    "retrieval": {
        "top_k": 25,
        "similarity_metric": "cosine",
    },
    "reranking": {
        "model": "rerank-v3.5",
        "top_n": 5,
        "max_tokens_per_doc": 4096,
    },
}


def load_config(config_path: str) -> Dict[str, Any]:
    """Load pipeline configuration from a YAML file.

    Falls back to default values for any missing keys.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A dictionary of configuration parameters.
    """
    path = Path(config_path)

    if not path.exists():
        logger.warning("Config file '%s' not found, using defaults", config_path)
        return DEFAULTS.copy()

    try:
        import yaml
    except ImportError:
        logger.warning("PyYAML not installed, using defaults. Install with: pip install pyyaml")
        return DEFAULTS.copy()

    with open(path) as f:
        user_config = yaml.safe_load(f) or {}

    # Merge user config with defaults
    config = DEFAULTS.copy()
    for section in config:
        if section in user_config:
            config[section] = {**config[section], **user_config[section]}

    logger.info("Loaded configuration from '%s'", config_path)
    return config
