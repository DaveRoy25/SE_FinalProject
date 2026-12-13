"""Hybrid Consistency Analysis — combines numerical, entity, and NLI classifications.

This module implements the decision precedence logic for combining multiple
consistency analysis results into a single unified finding.
"""

from __future__ import annotations

from dataclasses import dataclass

from framework.consistency import AnalysisResultType, SemanticFinding
from framework.entity_consistency import EntityFinding, EntityResult
from framework.numerical_consistency import NumericalFinding, NumericalResult


@dataclass(frozen=True)
class HybridFinding:
    """A unified finding combining all analysis dimensions.

    Attributes:
        relationship: The final combined relationship classification.
        method: The analysis method that determined the final decision.
        explanation: Human-readable explanation of the decision.
        similarity: Cosine similarity score from embedding retrieval.
        numerical_result: Optional numerical analysis result.
        entity_result: Optional entity analysis result.
        nli_classification: Original NLI classification before hybrid resolution.
        nli_scores_e_to_q: NLI scores for existing -> submitted direction.
        nli_scores_q_to_e: NLI scores for submitted -> existing direction.
    """

    relationship: AnalysisResultType
    method: str
    explanation: str
    similarity: float
    numerical_result: NumericalResult | None = None
    entity_result: EntityResult | None = None
    nli_classification: AnalysisResultType | None = None
    nli_scores_e_to_q: dict[str, float] | None = None
    nli_scores_q_to_e: dict[str, float] | None = None


def _numerical_to_analysis_type(finding: NumericalFinding) -> AnalysisResultType | None:
    """Map numerical finding to analysis result type."""
    mapping = {
        NumericalFinding.EQUIVALENT: AnalysisResultType.DUPLICATE,
        NumericalFinding.LOGICAL_CONFLICT: AnalysisResultType.CONFLICT,
        NumericalFinding.SPECIFICATION_CONFLICT: AnalysisResultType.CONFLICT,
        NumericalFinding.COMPLEMENTARY: AnalysisResultType.COMPATIBLE,
        NumericalFinding.NOT_COMPARABLE: None,
        NumericalFinding.UNCERTAIN: AnalysisResultType.UNCERTAIN,
        NumericalFinding.NOT_APPLICABLE: None,
    }
    return mapping.get(finding)


def _entity_to_analysis_type(finding: EntityFinding) -> AnalysisResultType | None:
    """Map entity finding to analysis result type."""
    mapping = {
        EntityFinding.EQUIVALENT: AnalysisResultType.DUPLICATE,
        EntityFinding.CONFLICT: AnalysisResultType.CONFLICT,
        EntityFinding.COMPATIBLE: AnalysisResultType.COMPATIBLE,
        EntityFinding.UNCERTAIN: AnalysisResultType.UNCERTAIN,
        EntityFinding.NOT_APPLICABLE: None,
    }
    return mapping.get(finding)


def _is_decisive_numerical(finding: NumericalFinding) -> bool:
    """Check whether a numerical finding determines the hybrid decision."""
    return finding in (
        NumericalFinding.EQUIVALENT,
        NumericalFinding.LOGICAL_CONFLICT,
        NumericalFinding.SPECIFICATION_CONFLICT,
    )


def _is_decisive_entity(finding: EntityFinding) -> bool:
    """Check if entity finding is decisive (EQUIVALENT, CONFLICT, COMPATIBLE)."""
    return finding in (
        EntityFinding.EQUIVALENT,
        EntityFinding.COMPATIBLE,
        EntityFinding.CONFLICT,
    )


def combine_analyses(
    numerical_result: NumericalResult | None,
    entity_result: EntityResult | None,
    nli_classification: AnalysisResultType | None,
    nli_scores_e_to_q: dict[str, float] | None,
    nli_scores_q_to_e: dict[str, float] | None,
    similarity: float,
) -> HybridFinding:
    """Combine numerical, entity, and NLI analyses using decision precedence.

    Decision priority:
    1. Numerical EQUIVALENT -> DUPLICATE; LOGICAL_CONFLICT or SPECIFICATION_CONFLICT -> CONFLICT.
    2. Otherwise, decisive entity findings determine DUPLICATE, CONFLICT or COMPATIBLE.
    3. Otherwise, preserve the existing NLI classification.
    4. For numerical COMPLEMENTARY, preserve NLI COMPATIBLE; otherwise return UNCERTAIN.

    Args:
        numerical_result: Result from numerical consistency analysis.
        entity_result: Result from entity consistency analysis.
        nli_classification: Original NLI classification (from bidirectional NLI).
        nli_scores_e_to_q: NLI scores for existing -> submitted direction.
        nli_scores_q_to_e: NLI scores for submitted -> existing direction.
        similarity: Cosine similarity score.

    Returns:
        HybridFinding with the combined decision and evidence.
    """
    # Priority 1: Decisive numerical findings
    if numerical_result is not None and _is_decisive_numerical(numerical_result.finding):
        analysis_type = _numerical_to_analysis_type(numerical_result.finding)
        if analysis_type is not None:
            return HybridFinding(
                relationship=analysis_type,
                method="numerical",
                explanation=numerical_result.explanation,
                similarity=similarity,
                numerical_result=numerical_result,
                entity_result=entity_result,
                nli_classification=nli_classification,
                nli_scores_e_to_q=nli_scores_e_to_q,
                nli_scores_q_to_e=nli_scores_q_to_e,
            )

    # Priority 2: Decisive entity findings
    if entity_result is not None and _is_decisive_entity(entity_result.finding):
        analysis_type = _entity_to_analysis_type(entity_result.finding)
        if analysis_type is not None:
            return HybridFinding(
                relationship=analysis_type,
                method="entity",
                explanation=entity_result.explanation,
                similarity=similarity,
                numerical_result=numerical_result,
                entity_result=entity_result,
                nli_classification=nli_classification,
                nli_scores_e_to_q=nli_scores_e_to_q,
                nli_scores_q_to_e=nli_scores_q_to_e,
            )

    # Priority 3: Preserve NLI classification if available
    if nli_classification is not None:
        # Priority 4: Special handling for numerical COMPLEMENTARY
        if (
            numerical_result is not None
            and numerical_result.finding == NumericalFinding.COMPLEMENTARY
        ):
            if nli_classification == AnalysisResultType.COMPATIBLE:
                return HybridFinding(
                    relationship=AnalysisResultType.COMPATIBLE,
                    method="nli",
                    explanation=(
                        f"Numerical constraints are complementary; "
                        f"NLI classification is COMPATIBLE. {numerical_result.explanation}"
                    ),
                    similarity=similarity,
                    numerical_result=numerical_result,
                    entity_result=entity_result,
                    nli_classification=nli_classification,
                    nli_scores_e_to_q=nli_scores_e_to_q,
                    nli_scores_q_to_e=nli_scores_q_to_e,
                )
            else:
                return HybridFinding(
                    relationship=AnalysisResultType.UNCERTAIN,
                    method="nli",
                    explanation=(
                        f"Numerical constraints are complementary but NLI classification "
                        f"is {nli_classification.value}. {numerical_result.explanation}"
                    ),
                    similarity=similarity,
                    numerical_result=numerical_result,
                    entity_result=entity_result,
                    nli_classification=nli_classification,
                    nli_scores_e_to_q=nli_scores_e_to_q,
                    nli_scores_q_to_e=nli_scores_q_to_e,
                )

        # Default: preserve NLI classification
        return HybridFinding(
            relationship=nli_classification,
            method="nli",
            explanation=f"NLI classification: {nli_classification.value}",
            similarity=similarity,
            numerical_result=numerical_result,
            entity_result=entity_result,
            nli_classification=nli_classification,
            nli_scores_e_to_q=nli_scores_e_to_q,
            nli_scores_q_to_e=nli_scores_q_to_e,
        )

    # No NLI classification available
    if numerical_result is not None and numerical_result.finding == NumericalFinding.COMPLEMENTARY:
        return HybridFinding(
            relationship=AnalysisResultType.UNCERTAIN,
            method="numerical",
            explanation=(
                f"Numerical constraints are complementary but no NLI classification available. "
                f"{numerical_result.explanation}"
            ),
            similarity=similarity,
            numerical_result=numerical_result,
            entity_result=entity_result,
            nli_classification=None,
            nli_scores_e_to_q=nli_scores_e_to_q,
            nli_scores_q_to_e=nli_scores_q_to_e,
        )

    # Fallback: UNCERTAIN
    return HybridFinding(
        relationship=AnalysisResultType.UNCERTAIN,
        method="fallback",
        explanation="Insufficient evidence from numerical, entity, and NLI analyses.",
        similarity=similarity,
        numerical_result=numerical_result,
        entity_result=entity_result,
        nli_classification=nli_classification,
        nli_scores_e_to_q=nli_scores_e_to_q,
        nli_scores_q_to_e=nli_scores_q_to_e,
    )


def create_semantic_finding_from_hybrid(
    requirement_id: str,
    original_text: str,
    hybrid_finding: HybridFinding,
) -> SemanticFinding:
    """Create a SemanticFinding from a HybridFinding.

    Args:
        requirement_id: The existing requirement ID.
        original_text: The existing requirement text.
        hybrid_finding: The combined hybrid finding.

    Returns:
        SemanticFinding with hybrid evidence preserved.
    """
    return SemanticFinding(
        requirement_id=requirement_id,
        original_text=original_text,
        relationship=hybrid_finding.relationship,
        method=hybrid_finding.method,
        similarity=hybrid_finding.similarity,
        explanation=hybrid_finding.explanation,
        nli_scores_e_to_q=hybrid_finding.nli_scores_e_to_q,
        nli_scores_q_to_e=hybrid_finding.nli_scores_q_to_e,
        numerical_result=hybrid_finding.numerical_result,
        entity_result=hybrid_finding.entity_result,
        nli_classification=hybrid_finding.nli_classification,
    )
