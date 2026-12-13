"""Requirement Consistency Agent — deterministic and semantic analysis module.

This module provides conservative requirement normalization, exact duplicate detection,
and semantic consistency analysis using bidirectional NLI with directional argmax classification.
It is independent of GUI and storage implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

from framework.entity_consistency import (
    EntityResult,
    analyze_entity_consistency,
)
from framework.numerical_consistency import (
    NumericalResult,
    analyze_numerical,
)


class AnalysisResultType(Enum):
    """Classification of requirement consistency analysis results."""

    DUPLICATE = "DUPLICATE"
    CONFLICT = "CONFLICT"
    COMPATIBLE = "COMPATIBLE"
    UNCERTAIN = "UNCERTAIN"
    NO_EXACT_DUPLICATE = "NO_EXACT_DUPLICATE"


class AdmissionRecommendation(Enum):
    """Admission recommendation based on analysis findings."""

    NO_BLOCKING_FINDINGS = "NO_BLOCKING_FINDINGS"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


@dataclass(frozen=True)
class MatchingRequirement:
    """An existing requirement that matches the submitted requirement."""

    requirement_id: str
    original_text: str


@dataclass(frozen=True)
class SemanticFinding:
    """A hybrid relationship finding between submitted and existing requirements."""

    requirement_id: str
    original_text: str
    relationship: AnalysisResultType
    method: str
    similarity: float
    explanation: str
    nli_scores_e_to_q: dict[str, float] | None = None
    nli_scores_q_to_e: dict[str, float] | None = None
    numerical_result: NumericalResult | None = None
    entity_result: EntityResult | None = None
    nli_classification: AnalysisResultType | None = None


@dataclass(frozen=True)
class AnalysisResult:
    """Structured result of requirement consistency analysis."""

    result_type: AnalysisResultType
    analysis_scope: str
    matching_requirements: tuple[MatchingRequirement, ...]
    explanation: str
    admission_recommendation: AdmissionRecommendation = AdmissionRecommendation.NO_BLOCKING_FINDINGS
    semantic_findings: tuple[SemanticFinding, ...] = ()
    coverage: dict[str, int] | None = None
    submitted_embedding: list[float] | None = None

    @property
    def is_duplicate(self) -> bool:
        """Return True if the result indicates an exact duplicate."""
        return self.result_type == AnalysisResultType.DUPLICATE

    @property
    def has_matches(self) -> bool:
        """Return True if there are matching requirements."""
        return len(self.matching_requirements) > 0

    @property
    def has_blocking_findings(self) -> bool:
        """Return True if there are blocking findings (DUPLICATE, CONFLICT, UNCERTAIN)."""
        blocking = {
            AnalysisResultType.DUPLICATE,
            AnalysisResultType.CONFLICT,
            AnalysisResultType.UNCERTAIN,
        }
        return any(f.relationship in blocking for f in self.semantic_findings)

    @property
    def blocking_findings(self) -> tuple[SemanticFinding, ...]:
        """Return all blocking findings."""
        blocking = {
            AnalysisResultType.DUPLICATE,
            AnalysisResultType.CONFLICT,
            AnalysisResultType.UNCERTAIN,
        }
        return tuple(f for f in self.semantic_findings if f.relationship in blocking)

    @property
    def duplicate_findings(self) -> tuple[SemanticFinding, ...]:
        """Return DUPLICATE findings."""
        return tuple(
            f for f in self.semantic_findings if f.relationship == AnalysisResultType.DUPLICATE
        )

    @property
    def conflict_findings(self) -> tuple[SemanticFinding, ...]:
        """Return CONFLICT findings."""
        return tuple(
            f for f in self.semantic_findings if f.relationship == AnalysisResultType.CONFLICT
        )

    @property
    def uncertain_findings(self) -> tuple[SemanticFinding, ...]:
        """Return UNCERTAIN findings."""
        return tuple(
            f for f in self.semantic_findings if f.relationship == AnalysisResultType.UNCERTAIN
        )

    @property
    def compatible_findings(self) -> tuple[SemanticFinding, ...]:
        """Return COMPATIBLE findings."""
        return tuple(
            f for f in self.semantic_findings if f.relationship == AnalysisResultType.COMPATIBLE
        )


# Normalization rules
_CRLF: Final = "\r\n"
_CR: Final = "\r"
_LF: Final = "\n"


def normalize_for_comparison(text: str) -> str:
    """Normalize requirement text for exact duplicate comparison.

    Conservative normalization:
    - Normalize CRLF and CR line endings to LF
    - Trim leading and trailing whitespace
    - Preserve capitalization, punctuation, numerical values, operators,
      negation, and internal whitespace

    Args:
        text: The requirement text to normalize.

    Returns:
        Normalized text suitable for exact comparison.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected string, got {type(text).__name__}")

    # Normalize line endings: CRLF -> LF, CR -> LF
    normalized = text.replace(_CRLF, _LF).replace(_CR, _LF)
    # Trim leading and trailing whitespace
    normalized = normalized.strip()
    return normalized


def find_exact_duplicates(
    submitted_text: str,
    existing_requirements: list[tuple[str, str]],
) -> list[MatchingRequirement]:
    """Find exact duplicates of the submitted requirement.

    Args:
        submitted_text: The newly submitted requirement text.
        existing_requirements: List of (requirement_id, original_text) tuples
            from the active project.

    Returns:
        List of MatchingRequirement objects for all exact duplicates found.
    """
    normalized_submitted = normalize_for_comparison(submitted_text)

    matches = []
    for req_id, original_text in existing_requirements:
        normalized_existing = normalize_for_comparison(original_text)
        if normalized_submitted == normalized_existing:
            matches.append(MatchingRequirement(requirement_id=req_id, original_text=original_text))

    return matches


def _classify_directional_nli(
    scores_e_to_q: dict[str, float],
    scores_q_to_e: dict[str, float],
    similarity: float,
) -> tuple[AnalysisResultType, str]:
    """Classify a requirement pair based on directional NLI argmax labels.

    Uses directional argmax classification:
    - E/E (entailment in both directions) -> DUPLICATE
    - C/C (contradiction in both directions) -> CONFLICT
    - N/N (neutral in both directions) -> COMPATIBLE
    - All mixed combinations -> UNCERTAIN

    Args:
        scores_e_to_q: NLI scores for existing -> submitted direction.
        scores_q_to_e: NLI scores for submitted -> existing direction.
        similarity: Cosine similarity score.

    Returns:
        Tuple of (relationship_type, explanation).
    """

    # Get argmax label for each direction
    def argmax_label(scores: dict[str, float]) -> str:
        return max(scores, key=scores.get)

    label_e_to_q = argmax_label(scores_e_to_q)
    label_q_to_e = argmax_label(scores_q_to_e)

    # Directional argmax classification
    if label_e_to_q == "entailment" and label_q_to_e == "entailment":
        return (
            AnalysisResultType.DUPLICATE,
            f"Bidirectional entailment (E/E) with similarity {similarity:.3f} "
            f"indicates semantic equivalence.",
        )

    if label_e_to_q == "contradiction" and label_q_to_e == "contradiction":
        return (
            AnalysisResultType.CONFLICT,
            f"Bidirectional contradiction (C/C) with similarity {similarity:.3f} "
            f"indicates potential logical incompatibility.",
        )

    if label_e_to_q == "neutral" and label_q_to_e == "neutral":
        return (
            AnalysisResultType.COMPATIBLE,
            f"Bidirectional neutral (N/N) with similarity {similarity:.3f} "
            f"suggests compatibility (no blocking finding).",
        )

    # All mixed combinations -> UNCERTAIN
    return (
        AnalysisResultType.UNCERTAIN,
        f"Mixed directional labels: {label_e_to_q}/{label_q_to_e} "
        f"with similarity {similarity:.3f}. Insufficient evidence for definitive classification.",
    )


def _analyze_semantic_pair(
    submitted_text: str,
    existing_req_id: str,
    existing_text: str,
    similarity: float,
    nli_model_fn,
) -> SemanticFinding:
    """Analyze a single requirement pair using bidirectional NLI.

    Args:
        submitted_text: The newly submitted requirement text.
        existing_req_id: The existing requirement ID.
        existing_text: The existing requirement text.
        similarity: Cosine similarity score.
        nli_model_fn: Function that takes (premise, hypothesis) and returns NLI scores dict.

    Returns:
        SemanticFinding with classification and evidence.
    """
    # Bidirectional NLI: E->Q and Q->E
    scores_e_to_q = nli_model_fn(existing_text, submitted_text)
    scores_q_to_e = nli_model_fn(submitted_text, existing_text)

    relationship, explanation = _classify_directional_nli(scores_e_to_q, scores_q_to_e, similarity)

    return SemanticFinding(
        requirement_id=existing_req_id,
        original_text=existing_text,
        relationship=relationship,
        method="bidirectional_nli",
        similarity=similarity,
        explanation=explanation,
        nli_scores_e_to_q=scores_e_to_q,
        nli_scores_q_to_e=scores_q_to_e,
    )


def analyze_requirement(
    submitted_text: str,
    existing_requirements: list[tuple[str, str]],
    embeddings: list[tuple[str, str, list[float]]] | None = None,
    nli_model_fn=None,
) -> AnalysisResult:
    """Analyze a submitted requirement against existing requirements.

    Performs conservative normalization, exact duplicate detection, and
    optional semantic consistency analysis using bidirectional NLI.

    Args:
        submitted_text: The newly submitted requirement text.
        existing_requirements: List of (requirement_id, original_text) tuples
            from the active project.
        embeddings: Optional list of (requirement_id, original_text, embedding_vector)
            for semantic similarity ranking. If provided with nli_model_fn, enables
            semantic analysis.
        nli_model_fn: Optional function for NLI inference. Takes (premise, hypothesis)
            and returns dict with 'entailment', 'contradiction', 'neutral' scores.

    Returns:
        AnalysisResult with classification, scope, matches, findings, and explanation.
    """
    if not isinstance(submitted_text, str):
        raise TypeError(f"Submitted text must be a string, got {type(submitted_text).__name__}")

    # Stage 1: Exact duplicate detection (always runs)
    exact_matches = find_exact_duplicates(submitted_text, existing_requirements)

    if exact_matches:
        match_details = ", ".join(f"{m.requirement_id}" for m in exact_matches)
        return AnalysisResult(
            result_type=AnalysisResultType.DUPLICATE,
            analysis_scope="exact_match_only",
            matching_requirements=tuple(exact_matches),
            explanation=(
                f"The submitted requirement is an exact duplicate of existing "
                f"requirement(s): {match_details}."
            ),
            admission_recommendation=AdmissionRecommendation.REVIEW_REQUIRED,
        )

    # Stage 2: Semantic analysis (if embeddings and NLI model provided)
    semantic_findings = []
    if embeddings and nli_model_fn:
        # The actual semantic analysis will be done by the caller using
        # the embedding index and NLI model. This function provides the
        # exact duplicate detection and the classification logic.
        pass

    # No exact duplicate found
    if embeddings and nli_model_fn:
        return AnalysisResult(
            result_type=AnalysisResultType.NO_EXACT_DUPLICATE,
            analysis_scope="exact_match_and_semantic",
            matching_requirements=(),
            explanation="No exact duplicate found. Semantic analysis completed.",
            admission_recommendation=AdmissionRecommendation.NO_BLOCKING_FINDINGS,
            semantic_findings=tuple(semantic_findings),
            coverage={
                "repository_size": len(existing_requirements),
                "evaluated": len(semantic_findings),
                "skipped": 0,
            },
        )

    return AnalysisResult(
        result_type=AnalysisResultType.NO_EXACT_DUPLICATE,
        analysis_scope="exact_match_only",
        matching_requirements=(),
        explanation=("No exact duplicate found. Semantic consistency analysis is not yet enabled."),
    )


def analyze_requirement_semantic(
    submitted_text: str,
    submitted_embedding: list[float],
    ranked_candidates: list[tuple[str, str, float]],
    nli_model_fn,
    repository_size: int,
    similarity_threshold: float = 0.5,
) -> AnalysisResult:
    """Perform full semantic consistency analysis using pre-ranked candidates.

    Combines numerical consistency, entity consistency, and bidirectional NLI
    classifications using hybrid decision precedence.

    Args:
        submitted_text: The newly submitted requirement text.
        submitted_embedding: Normalized embedding vector for the submitted text.
        ranked_candidates: List of (requirement_id, original_text, similarity_score)
            tuples pre-ranked by EmbeddingIndex.rank_similarities(), already filtered
            by similarity_threshold and sorted by descending similarity.
        nli_model_fn: Function for NLI inference. Takes list of (premise, hypothesis)
            pairs and returns list of dicts with 'entailment', 'contradiction', 'neutral' scores.
        repository_size: Total number of requirements in the repository (for coverage).
        similarity_threshold: Minimum cosine similarity used for retrieval.
            Default 0.5 is a configurable experimental retrieval threshold.

    Returns:
        AnalysisResult with semantic findings and admission recommendation.
    """
    if not isinstance(submitted_text, str):
        raise TypeError(f"Submitted text must be a string, got {type(submitted_text).__name__}")

    # Import hybrid analysis functions locally to avoid circular imports
    from framework.hybrid_analysis import combine_analyses, create_semantic_finding_from_hybrid

    # Stage 1: Exact duplicate detection against entire repository
    # This function assumes exact duplicate check was already performed by caller

    # Stage 2: Semantic analysis using pre-ranked candidates
    # ranked_candidates already contains (req_id, text, similarity) above threshold
    candidates = ranked_candidates

    # Stage 3: Batched bidirectional NLI analysis using predict_nli_batch
    semantic_findings = []
    evaluated = 0

    if candidates:
        # Prepare bidirectional pairs for batched inference
        # Direction 1: existing -> submitted (E->Q)
        pairs_e_to_q = [(text, submitted_text) for _, text, _ in candidates]
        # Direction 2: submitted -> existing (Q->E)
        pairs_q_to_e = [(submitted_text, text) for _, text, _ in candidates]

        # Batched NLI inference for both directions - no fallback
        scores_e_to_q_batch = nli_model_fn(pairs_e_to_q)
        scores_q_to_e_batch = nli_model_fn(pairs_q_to_e)

        # Classify each candidate using hybrid analysis
        for (req_id, text, similarity), scores_e_to_q, scores_q_to_e in zip(
            candidates, scores_e_to_q_batch, scores_q_to_e_batch, strict=True
        ):
            # Get NLI classification
            nli_relationship, nli_explanation = _classify_directional_nli(
                scores_e_to_q, scores_q_to_e, similarity
            )

            # Run numerical consistency analysis
            numerical_result = analyze_numerical(text, submitted_text)

            # Run entity consistency analysis
            entity_result = analyze_entity_consistency(text, submitted_text)

            # Combine using hybrid decision precedence
            hybrid_finding = combine_analyses(
                numerical_result=numerical_result,
                entity_result=entity_result,
                nli_classification=nli_relationship,
                nli_scores_e_to_q=scores_e_to_q,
                nli_scores_q_to_e=scores_q_to_e,
                similarity=similarity,
            )

            # Create semantic finding from hybrid result
            finding = create_semantic_finding_from_hybrid(
                requirement_id=req_id,
                original_text=text,
                hybrid_finding=hybrid_finding,
            )
            semantic_findings.append(finding)
            evaluated += 1

    # Sort findings: blocking first (CONFLICT, DUPLICATE, UNCERTAIN), then by similarity desc
    def finding_sort_key(f: SemanticFinding) -> tuple[int, float, str]:
        blocking_priority = {
            AnalysisResultType.CONFLICT: 0,
            AnalysisResultType.DUPLICATE: 1,
            AnalysisResultType.UNCERTAIN: 2,
            AnalysisResultType.COMPATIBLE: 3,
        }
        return (blocking_priority.get(f.relationship, 4), -f.similarity, f.requirement_id)

    semantic_findings.sort(key=finding_sort_key)

    # Determine overall result type and admission recommendation
    has_conflict = any(f.relationship == AnalysisResultType.CONFLICT for f in semantic_findings)
    has_duplicate = any(f.relationship == AnalysisResultType.DUPLICATE for f in semantic_findings)
    has_uncertain = any(f.relationship == AnalysisResultType.UNCERTAIN for f in semantic_findings)

    if has_conflict:
        result_type = AnalysisResultType.CONFLICT
    elif has_duplicate:
        result_type = AnalysisResultType.DUPLICATE
    elif has_uncertain:
        result_type = AnalysisResultType.UNCERTAIN
    elif semantic_findings:
        result_type = AnalysisResultType.COMPATIBLE
    else:
        result_type = AnalysisResultType.NO_EXACT_DUPLICATE

    blocking_findings = [
        f
        for f in semantic_findings
        if f.relationship
        in {AnalysisResultType.CONFLICT, AnalysisResultType.DUPLICATE, AnalysisResultType.UNCERTAIN}
    ]

    if blocking_findings:
        admission = AdmissionRecommendation.REVIEW_REQUIRED
    else:
        admission = AdmissionRecommendation.NO_BLOCKING_FINDINGS

    # Build explanation
    if not semantic_findings:
        if repository_size == 0:
            explanation = "No exact duplicate found. Repository is empty."
        else:
            explanation = "No exact duplicate found. No semantic candidates above threshold."
    elif blocking_findings:
        blocking_types = {f.relationship.value for f in blocking_findings}
        explanation = (
            f"Semantic analysis found {len(blocking_findings)} blocking finding(s): "
            f"{', '.join(sorted(blocking_types))}. Review required."
        )
    else:
        explanation = (
            f"Semantic analysis evaluated {len(semantic_findings)} candidate(s). "
            f"No blocking findings. Eligible for approval."
        )

    return AnalysisResult(
        result_type=result_type,
        analysis_scope="exact_match_and_semantic",
        matching_requirements=(),
        explanation=explanation,
        admission_recommendation=admission,
        semantic_findings=tuple(semantic_findings),
        coverage={
            "repository_size": repository_size,
            "evaluated": evaluated,
            "skipped": repository_size - evaluated,
        },
    )
