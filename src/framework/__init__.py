"""
AI-Driven Framework for Requirement-Based Test Generation
and Real-Time External Software Validation.

This package provides the core framework for transforming
natural-language software requirements into executable tests
and validating software behavior through externally observable
interfaces.
"""

from framework.consistency import (
    AdmissionRecommendation,
    AnalysisResult,
    AnalysisResultType,
    MatchingRequirement,
    SemanticFinding,
    analyze_requirement,
    analyze_requirement_semantic,
    find_exact_duplicates,
    normalize_for_comparison,
)
from framework.embedding import (
    encode_batch,
    encode_text,
    get_embedding_dimension,
    get_model_name,
    get_model_revision,
    get_preprocessing_version,
    is_model_loaded,
    unload_model,
)
from framework.embedding_cache import (
    EmbeddingCacheEntry,
    EmbeddingCacheInspector,
    EmbeddingCacheManager,
    EmbeddingCacheStatus,
    EmbeddingCacheSynchronizer,
    EmbeddingCacheSynchronizerError,
)
from framework.entity_analysis import (
    EntityContext,
    TechnicalEntity,
    analyze_entity_context,
    extract_entities,
)
from framework.entity_consistency import (
    EntityBehavior,
    EntityFinding,
    EntityResult,
    analyze_entity_consistency,
    extract_behavior,
)
from framework.nli import (
    get_model_name as get_nli_model_name,
)
from framework.nli import (
    get_model_revision as get_nli_model_revision,
)
from framework.nli import (
    is_model_loaded as is_nli_model_loaded,
)
from framework.nli import (
    predict_nli,
    predict_nli_batch,
)
from framework.nli import (
    unload_model as unload_nli_model,
)

__version__ = "0.1.0"

__all__ = [
    # Embedding cache
    "EmbeddingCacheEntry",
    "EmbeddingCacheInspector",
    "EmbeddingCacheManager",
    "EmbeddingCacheStatus",
    "EmbeddingCacheSynchronizer",
    "EmbeddingCacheSynchronizerError",
    # Consistency analysis
    "AnalysisResult",
    "AnalysisResultType",
    "AdmissionRecommendation",
    "MatchingRequirement",
    "SemanticFinding",
    "analyze_requirement",
    "analyze_requirement_semantic",
    "find_exact_duplicates",
    "normalize_for_comparison",
    # Embedding service
    "encode_text",
    "encode_batch",
    "get_embedding_dimension",
    "get_model_name",
    "get_model_revision",
    "get_preprocessing_version",
    "is_model_loaded",
    "unload_model",
    # NLI service
    "predict_nli",
    "predict_nli_batch",
    "get_nli_model_name",
    "get_nli_model_revision",
    "is_nli_model_loaded",
    "unload_nli_model",
    # Entity analysis
    "TechnicalEntity",
    "EntityContext",
    "extract_entities",
    "analyze_entity_context",
    # Entity consistency
    "EntityFinding",
    "EntityBehavior",
    "EntityResult",
    "extract_behavior",
    "analyze_entity_consistency",
]
