"""NLI Model Service for requirement consistency analysis.

This module provides a lazy-loading NLI service using
cross-encoder/nli-deberta-v3-small with CPU inference.
Explicitly requests raw logits and applies softmax once.
No silent fallbacks for tokenization or label mapping.
"""

from __future__ import annotations

import logging
from typing import Final

import numpy as np

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# Model configuration
_MODEL_NAME: Final = "cross-encoder/nli-deberta-v3-small"
_MODEL_REVISION: Final = "fa2804872c3b4bd748f38c0185cc85775361e735"  # Verified local model revision
_BATCH_SIZE: Final = 16
_MAX_TOKENS: Final = 512  # Model's maximum token limit

# Global model instance for reuse
_model: CrossEncoder | None = None
_label_mapping: dict[int, str] | None = None


def _get_model() -> CrossEncoder:
    """Get or create the cross-encoder model instance.

    Loads the model lazily on first use and reuses it across calls.
    Uses local model files only; raises clear error if model assets are missing.

    Returns:
        The loaded CrossEncoder model.

    Raises:
        RuntimeError: If model cannot be loaded from local files.
        ImportError: If sentence-transformers is not installed.
    """
    global _model, _label_mapping

    if _model is not None:
        return _model

    if CrossEncoder is None:
        raise ImportError(
            "sentence-transformers package is required for NLI service. "
            "Install it with: pip install sentence-transformers"
        )

    try:
        # Load model from standard Hugging Face cache only (no downloads during inference)
        _model = CrossEncoder(
            _MODEL_NAME,
            revision=_MODEL_REVISION,
            local_files_only=True,
            device="cpu",
        )
        # Read label mapping dynamically from model config - FAIL if not available
        if not (hasattr(_model, "config") and hasattr(_model.config, "id2label")):
            raise RuntimeError(
                f"Model '{_MODEL_NAME}' config missing id2label attribute. "
                f"Cannot determine label mapping. Model config: {_model.config}"
            )
        _label_mapping = _model.config.id2label
        logger.info("Loaded NLI model label mapping: %s", _label_mapping)

        # Validate label mapping has required labels
        required_labels = {"entailment", "neutral", "contradiction"}
        actual_labels = set(_label_mapping.values())
        if not required_labels.issubset(actual_labels):
            raise RuntimeError(
                f"Model label mapping missing required labels. "
                f"Required: {required_labels}, Got: {actual_labels}"
            )

        logger.info("Loaded NLI model: %s (revision: %s)", _MODEL_NAME, _MODEL_REVISION)
    except OSError as e:
        raise RuntimeError(
            f"Failed to load NLI model '{_MODEL_NAME}' "
            f"(revision: {_MODEL_REVISION}) from local cache. "
            f"Model assets not found in the standard Hugging Face cache. "
            f"Run model download during setup: "
            f'python -c "from sentence_transformers import CrossEncoder; '
            f"CrossEncoder('{_MODEL_NAME}', revision='{_MODEL_REVISION}')\""
        ) from e

    return _model


def _validate_nli_scores(scores: dict[str, float]) -> dict[str, float]:
    """Validate NLI scores.

    Args:
        scores: Dictionary with entailment, neutral, contradiction scores.

    Returns:
        Validated scores dictionary.

    Raises:
        ValueError: If scores are invalid.
    """
    required_keys = {"entailment", "neutral", "contradiction"}
    if set(scores.keys()) != required_keys:
        raise ValueError(f"NLI scores must have keys {required_keys}, got {set(scores.keys())}")

    for key, value in scores.items():
        if not isinstance(value, (int, float)):
            raise ValueError(f"NLI score '{key}' must be a number, got {type(value).__name__}")
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"NLI score '{key}' must be in [0, 1], got {value}")

    total = sum(scores.values())
    if not (0.99 <= total <= 1.01):  # Allow small numerical error
        raise ValueError(f"NLI scores must sum to 1.0, got {total}")

    return scores


def _logits_to_scores(logits: np.ndarray) -> dict[str, float]:
    """Convert raw logits to validated NLI scores using explicit softmax.

    Args:
        logits: Raw logits array of shape (3,).

    Returns:
        Dictionary with 'entailment', 'neutral', 'contradiction' scores.

    Raises:
        ValueError: If logits are invalid or label mapping fails.
        RuntimeError: If label mapping not initialized.
    """
    # Validate output shape
    if logits.shape != (3,):
        raise ValueError(f"Unexpected logits shape: {logits.shape}, expected (3,)")

    # Validate finite scores
    if not np.all(np.isfinite(logits)):
        raise ValueError("Model returned non-finite logits")

    # Apply softmax exactly once
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    # Validate probabilities are finite and sum to 1
    if not np.all(np.isfinite(probs)):
        raise ValueError("Softmax produced non-finite probabilities")

    prob_sum = np.sum(probs)
    if not (0.99 <= prob_sum <= 1.01):
        raise ValueError(f"Probabilities sum to {prob_sum}, expected ~1.0")

    # Map logits to labels using dynamic label mapping - FAIL if not initialized
    if _label_mapping is None:
        raise RuntimeError("Label mapping not initialized. Call _get_model() first.")

    scores = {}
    for idx in range(3):
        label = _label_mapping.get(idx)
        if label is None:
            raise ValueError(f"Missing label at index {idx} in model config id2label")
        if label in ("entailment", "neutral", "contradiction"):
            scores[label] = float(probs[idx])
        else:
            raise ValueError(f"Unexpected label '{label}' at index {idx} in model config")

    # Ensure all three required labels are present
    required_labels = {"entailment", "neutral", "contradiction"}
    if set(scores.keys()) != required_labels:
        raise ValueError(
            f"Missing required labels. Got: {set(scores.keys())}, expected: {required_labels}"
        )

    return _validate_nli_scores(scores)


def predict_nli(premise: str, hypothesis: str) -> dict[str, float]:
    """Predict NLI relationship between premise and hypothesis.

    Args:
        premise: The premise text (existing requirement).
        hypothesis: The hypothesis text (submitted requirement).

    Returns:
        Dictionary with 'entailment', 'neutral', 'contradiction' scores summing to 1.0.

    Raises:
        TypeError: If inputs are not strings.
        ValueError: If inputs are empty, exceed token limit, or validation fails.
        RuntimeError: If model cannot be loaded or label mapping unavailable.
    """
    if not isinstance(premise, str):
        raise TypeError(f"Premise must be a string, got {type(premise).__name__}")
    if not isinstance(hypothesis, str):
        raise TypeError(f"Hypothesis must be a string, got {type(hypothesis).__name__}")

    premise = premise.strip()
    hypothesis = hypothesis.strip()

    if not premise:
        raise ValueError("Premise cannot be empty or whitespace-only")
    if not hypothesis:
        raise ValueError("Hypothesis cannot be empty or whitespace-only")

    model = _get_model()

    # Check token length before inference - reject if exceeding model's token limit
    # Use the model's tokenizer to count tokens accurately - FAIL if tokenization fails
    tokenized = model.tokenizer(
        premise,
        hypothesis,
        truncation=False,
        add_special_tokens=True,
        return_tensors=None,
    )
    total_tokens = len(tokenized["input_ids"])
    if total_tokens > _MAX_TOKENS:
        raise ValueError(
            f"Input exceeds model's maximum token limit of {_MAX_TOKENS}. "
            f"Got {total_tokens} tokens (premise + hypothesis). "
            f"Please shorten the input texts."
        )

    # CrossEncoder.predict returns logits, we apply softmax exactly once
    logits = model.predict([(premise, hypothesis)], convert_to_numpy=True)
    # logits shape: (1, 3)

    # Validate output shape
    if logits.shape != (1, 3):
        raise ValueError(f"Unexpected model output shape: {logits.shape}, expected (1, 3)")

    return _logits_to_scores(logits[0])


def predict_nli_batch(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    """Predict NLI relationships for a batch of premise-hypothesis pairs.

    Args:
        pairs: List of (premise, hypothesis) tuples.

    Returns:
        List of dictionaries with 'entailment', 'neutral', 'contradiction' scores.

    Raises:
        TypeError: If inputs are not valid.
        ValueError: If inputs are empty, exceed token limit, or validation fails.
        RuntimeError: If model cannot be loaded or label mapping unavailable.
    """
    if not isinstance(pairs, list):
        raise TypeError(f"Expected list of pairs, got {type(pairs).__name__}")

    if not pairs:
        raise ValueError("Pairs list cannot be empty")

    validated_pairs = []
    for i, (premise, hypothesis) in enumerate(pairs):
        if not isinstance(premise, str):
            raise TypeError(f"Premise at index {i} must be a string, got {type(premise).__name__}")
        if not isinstance(hypothesis, str):
            raise TypeError(
                f"Hypothesis at index {i} must be a string, got {type(hypothesis).__name__}"
            )

        premise = premise.strip()
        hypothesis = hypothesis.strip()

        if not premise:
            raise ValueError(f"Premise at index {i} cannot be empty or whitespace-only")
        if not hypothesis:
            raise ValueError(f"Hypothesis at index {i} cannot be empty or whitespace-only")

        validated_pairs.append((premise, hypothesis))

    model = _get_model()

    # Check token length for each pair - reject if any exceeds model's token limit
    # FAIL if tokenization fails - no silent fallback
    for i, (premise, hypothesis) in enumerate(validated_pairs):
        tokenized = model.tokenizer(
            premise,
            hypothesis,
            truncation=False,
            add_special_tokens=True,
            return_tensors=None,
        )
        total_tokens = len(tokenized["input_ids"])
        if total_tokens > _MAX_TOKENS:
            raise ValueError(
                f"Input pair at index {i} exceeds model's maximum token limit "
                f"of {_MAX_TOKENS}. Got {total_tokens} tokens "
                f"(premise + hypothesis). Please shorten the input texts."
            )

    # Process in batches of _BATCH_SIZE
    results = []
    for batch_start in range(0, len(validated_pairs), _BATCH_SIZE):
        batch_end = min(batch_start + _BATCH_SIZE, len(validated_pairs))
        batch_pairs = validated_pairs[batch_start:batch_end]

        logits = model.predict(batch_pairs, convert_to_numpy=True)
        # logits shape: (batch_size, 3)

        # Validate output shape
        if logits.shape != (len(batch_pairs), 3):
            raise ValueError(
                f"Unexpected model output shape: {logits.shape}, expected ({len(batch_pairs)}, 3)"
            )

        # Validate finite scores
        if not np.all(np.isfinite(logits)):
            raise ValueError("Model returned non-finite logits")

        for i in range(logits.shape[0]):
            pair_logits = logits[i]
            results.append(_logits_to_scores(pair_logits))

    return results


def get_model_name() -> str:
    """Get the name of the NLI model being used.

    Returns:
        The model name string.
    """
    return _MODEL_NAME


def get_model_revision() -> str:
    """Get the pinned revision of the NLI model.

    Returns:
        The model revision string.
    """
    return _MODEL_REVISION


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
    global _model, _label_mapping
    if _model is not None:
        del _model
        _model = None
        _label_mapping = None
        logger.info("Unloaded NLI model")
