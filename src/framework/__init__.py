"""
AI-Driven Framework for Requirement-Based Test Generation
and Real-Time External Software Validation.

This package provides the core framework for transforming
natural-language software requirements into executable tests
and validating software behavior through externally observable
interfaces.
"""

from framework.embedding_cache import (
    EmbeddingCacheEntry,
    EmbeddingCacheInspector,
    EmbeddingCacheManager,
    EmbeddingCacheStatus,
    EmbeddingCacheSynchronizer,
    EmbeddingCacheSynchronizerError,
)

__version__ = "0.1.0"

__all__ = [
    "EmbeddingCacheEntry",
    "EmbeddingCacheInspector",
    "EmbeddingCacheManager",
    "EmbeddingCacheStatus",
    "EmbeddingCacheSynchronizer",
    "EmbeddingCacheSynchronizerError",
]
