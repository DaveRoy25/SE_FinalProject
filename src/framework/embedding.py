"""Embedding Model Service for requirement consistency analysis.

This module provides a lazy-loading embedding service using
sentence-transformers/all-MiniLM-L6-v2 with CPU inference.
"""

from __future__ import annotations

import logging
from typing import Final

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# Model configuration
_MODEL_NAME: Final = "sentence-transformers/all-MiniLM-L6-v2"
_MODEL_REVISION: Final = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_PREPROCESSING_VERSION: Final = 1
_EXPECTED_DIMENSION: Final = 384

# Global model instance for reuse
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Get or create the sentence transformer model instance.

    Loads the model lazily on first use and reuses it across calls.
    Uses local model files only; raises clear error if model assets are missing.

    Returns:
        The loaded SentenceTransformer model.

    Raises:
        RuntimeError: If model cannot be loaded from local files.
        ImportError: If sentence-transformers is not installed.
    """
    global _model

    if _model is not None:
        return _model

    if SentenceTransformer is None:
        raise ImportError(
            "sentence-transformers package is required for embedding service. "
            "Install it with: pip install sentence-transformers"
        )

    try:
        # Load model from standard Hugging Face cache only (no downloads during inference)
        _model = SentenceTransformer(
            _MODEL_NAME,
            revision=_MODEL_REVISION,
            local_files_only=True,
            device="cpu",
        )
        logger.info("Loaded embedding model: %s (revision: %s)", _MODEL_NAME, _MODEL_REVISION)
    except OSError as e:
        raise RuntimeError(
            f"Failed to load embedding model '{_MODEL_NAME}' "
            f"(revision: {_MODEL_REVISION}) from local cache. "
            f"Model assets not found in the standard Hugging Face cache. "
            f"Run model download during setup: "
            f'python -c "from sentence_transformers import SentenceTransformer; '
            f"SentenceTransformer('{_MODEL_NAME}', revision='{_MODEL_REVISION}')\""
        ) from e

    return _model


def _validate_embedding(
    embedding: np.ndarray, expected_dim: int = _EXPECTED_DIMENSION
) -> np.ndarray:
    """Validate and normalize an embedding vector.

    Args:
        embedding: The embedding array to validate.
        expected_dim: Expected embedding dimension.

    Returns:
        Validated float32 embedding array.

    Raises:
        ValueError: If embedding is invalid (wrong shape, non-finite, zero norm).
    """
    if not isinstance(embedding, np.ndarray):
        raise ValueError(f"Expected numpy array, got {type(embedding).__name__}")

    if embedding.ndim != 1:
        raise ValueError(f"Expected 1D embedding, got {embedding.ndim}D array")

    if embedding.shape[0] != expected_dim:
        raise ValueError(f"Expected embedding dimension {expected_dim}, got {embedding.shape[0]}")

    if not np.isfinite(embedding).all():
        raise ValueError("Embedding contains non-finite values (NaN or Inf)")

    norm = np.linalg.norm(embedding)
    if norm == 0:
        raise ValueError("Embedding has zero norm")

    # Normalize to unit length and ensure float32
    normalized = (embedding / norm).astype(np.float32)

    # Final validation
    if normalized.shape[0] != expected_dim:
        raise ValueError("Normalized embedding has unexpected dimension")

    if not np.isclose(np.linalg.norm(normalized), 1.0, rtol=1e-5):
        raise ValueError("Normalized embedding is not unit length")

    return normalized


def _validate_embeddings_batch(
    embeddings: np.ndarray, expected_dim: int = _EXPECTED_DIMENSION
) -> np.ndarray:
    """Validate and normalize a batch of embedding vectors.

    Args:
        embeddings: The embeddings array to validate (n_samples, dim).
        expected_dim: Expected embedding dimension.

    Returns:
        Validated float32 embeddings array.

    Raises:
        ValueError: If embeddings are invalid.
    """
    if not isinstance(embeddings, np.ndarray):
        raise ValueError(f"Expected numpy array, got {type(embeddings).__name__}")

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got {embeddings.ndim}D array")

    if embeddings.shape[1] != expected_dim:
        raise ValueError(f"Expected embedding dimension {expected_dim}, got {embeddings.shape[1]}")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values (NaN or Inf)")

    # Check for zero-norm vectors
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(norms == 0):
        zero_indices = np.where(norms == 0)[0]
        raise ValueError(f"Embeddings at indices {zero_indices.tolist()} have zero norm")

    # Normalize all vectors to unit length and ensure float32
    normalized = (embeddings / norms[:, np.newaxis]).astype(np.float32)

    # Final validation
    if normalized.shape[1] != expected_dim:
        raise ValueError("Normalized embeddings have unexpected dimension")

    final_norms = np.linalg.norm(normalized, axis=1)
    if not np.allclose(final_norms, 1.0, rtol=1e-5):
        raise ValueError("Normalized embeddings are not unit length")

    return normalized


def encode_text(text: str) -> np.ndarray:
    """Encode a single text into a normalized embedding vector.

    Args:
        text: The input text to encode.

    Returns:
        Normalized float32 embedding vector of shape (384,).

    Raises:
        TypeError: If text is not a string.
        ValueError: If text is empty or embedding validation fails.
        RuntimeError: If model cannot be loaded.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected string, got {type(text).__name__}")

    text = text.strip()
    if not text:
        raise ValueError("Input text cannot be empty or whitespace-only")

    model = _get_model()
    embedding = model.encode(text, convert_to_numpy=True, normalize_embeddings=False)
    return _validate_embedding(embedding)


def encode_batch(texts: list[str]) -> np.ndarray:
    """Encode a batch of texts into normalized embedding vectors.

    Args:
        texts: List of input texts to encode.

    Returns:
        Normalized float32 embeddings array of shape (n_texts, 384).

    Raises:
        TypeError: If texts is not a list of strings.
        ValueError: If texts list is empty, contains non-strings, or validation fails.
        RuntimeError: If model cannot be loaded.
    """
    if not isinstance(texts, list):
        raise TypeError(f"Expected list of strings, got {type(texts).__name__}")

    if not texts:
        raise ValueError("Input texts list cannot be empty")

    # Validate all inputs are non-empty strings
    validated_texts = []
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(f"Expected string at index {i}, got {type(text).__name__}")
        text = text.strip()
        if not text:
            raise ValueError(f"Text at index {i} cannot be empty or whitespace-only")
        validated_texts.append(text)

    model = _get_model()
    embeddings = model.encode(validated_texts, convert_to_numpy=True, normalize_embeddings=False)

    # Validate that the number of returned embeddings matches the number of input texts
    if embeddings.shape[0] != len(validated_texts):
        raise ValueError(
            f"Model returned {embeddings.shape[0]} embeddings "
            f"for {len(validated_texts)} input texts"
        )

    return _validate_embeddings_batch(embeddings)


def get_embedding_dimension() -> int:
    """Get the expected embedding dimension for the current model.

    Returns:
        The embedding dimension (384 for all-MiniLM-L6-v2).
    """
    return _EXPECTED_DIMENSION


def get_model_name() -> str:
    """Get the name of the embedding model being used.

    Returns:
        The model name string.
    """
    return _MODEL_NAME


def get_model_revision() -> str:
    """Get the pinned revision of the embedding model.

    Returns:
        The model revision string.
    """
    return _MODEL_REVISION


def get_preprocessing_version() -> int:
    """Get the preprocessing version for the embedding pipeline.

    Returns:
        The preprocessing version integer.
    """
    return _PREPROCESSING_VERSION


def is_model_loaded() -> bool:
    """Check if the model is currently loaded in memory.

    Returns:
        True if model is loaded, False otherwise.
    """
    return _model is not None


def unload_model() -> None:
    """Unload the model from memory to free resources.

    This is useful for testing or when the model is no longer needed.
    """
    global _model
    if _model is not None:
        del _model
        _model = None
        logger.info("Unloaded embedding model")
