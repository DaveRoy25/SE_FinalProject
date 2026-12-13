"""Tests for the Hybrid Consistency Analysis module."""

from __future__ import annotations

import pytest

from framework.consistency import AnalysisResultType
from framework.entity_consistency import EntityFinding, EntityResult
from framework.hybrid_analysis import (
    HybridFinding,
    combine_analyses,
    create_semantic_finding_from_hybrid,
)
from framework.numerical_consistency import NumericalFinding, NumericalResult


class TestHybridDecisionPrecedence:
    """Tests for hybrid decision precedence logic."""

    def _make_numerical_result(
        self, finding: NumericalFinding, explanation: str = "test"
    ) -> NumericalResult:
        return NumericalResult(finding=finding, explanation=explanation)

    def _make_entity_result(
        self, finding: EntityFinding, explanation: str = "test"
    ) -> EntityResult:
        return EntityResult(finding=finding, explanation=explanation)

    def test_priority_1_numerical_equivalent_returns_duplicate(self) -> None:
        """Numerical EQUIVALENT -> DUPLICATE (highest priority)."""
        numerical = self._make_numerical_result(NumericalFinding.EQUIVALENT)
        entity = self._make_entity_result(EntityFinding.CONFLICT)
        nli = AnalysisResultType.COMPATIBLE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.DUPLICATE
        assert result.method == "numerical"

    def test_priority_1_numerical_logical_conflict_returns_conflict(self) -> None:
        """Numerical LOGICAL_CONFLICT -> CONFLICT (highest priority)."""
        numerical = self._make_numerical_result(NumericalFinding.LOGICAL_CONFLICT)
        entity = self._make_entity_result(EntityFinding.EQUIVALENT)
        nli = AnalysisResultType.DUPLICATE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.CONFLICT
        assert result.method == "numerical"

    def test_priority_1_numerical_specification_conflict_returns_conflict(self) -> None:
        """Numerical SPECIFICATION_CONFLICT -> CONFLICT (highest priority)."""
        numerical = self._make_numerical_result(NumericalFinding.SPECIFICATION_CONFLICT)
        entity = self._make_entity_result(EntityFinding.COMPATIBLE)
        nli = AnalysisResultType.COMPATIBLE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.CONFLICT
        assert result.method == "numerical"

    def test_priority_2_entity_equivalent_returns_duplicate(self) -> None:
        """Entity EQUIVALENT -> DUPLICATE when numerical is not decisive."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_APPLICABLE)
        entity = self._make_entity_result(EntityFinding.EQUIVALENT)
        nli = AnalysisResultType.CONFLICT

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.DUPLICATE
        assert result.method == "entity"

    def test_priority_2_entity_conflict_returns_conflict(self) -> None:
        """Entity CONFLICT -> CONFLICT when numerical is not decisive."""
        numerical = self._make_numerical_result(NumericalFinding.UNCERTAIN)
        entity = self._make_entity_result(EntityFinding.CONFLICT)
        nli = AnalysisResultType.DUPLICATE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.CONFLICT
        assert result.method == "entity"

    def test_priority_2_entity_compatible_returns_compatible(self) -> None:
        """Entity COMPATIBLE -> COMPATIBLE when numerical is not decisive."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_COMPARABLE)
        entity = self._make_entity_result(EntityFinding.COMPATIBLE)
        nli = AnalysisResultType.CONFLICT

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.COMPATIBLE
        assert result.method == "entity"

    def test_priority_3_preserves_nli_when_no_decisive_numerical_or_entity(self) -> None:
        """Preserve NLI classification when numerical and entity are not decisive."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_APPLICABLE)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.DUPLICATE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05},
            nli_scores_q_to_e={"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.DUPLICATE
        assert result.method == "nli"

    def test_priority_3_preserves_nli_conflict(self) -> None:
        """Preserve NLI CONFLICT when numerical and entity are not decisive."""
        numerical = self._make_numerical_result(NumericalFinding.UNCERTAIN)
        entity = self._make_entity_result(EntityFinding.UNCERTAIN)
        nli = AnalysisResultType.CONFLICT

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8},
            nli_scores_q_to_e={"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.CONFLICT
        assert result.method == "nli"

    def test_priority_3_preserves_nli_compatible(self) -> None:
        """Preserve NLI COMPATIBLE when numerical and entity are not decisive."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_COMPARABLE)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.COMPATIBLE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.COMPATIBLE
        assert result.method == "nli"

    def test_priority_3_preserves_nli_uncertain(self) -> None:
        """Preserve NLI UNCERTAIN when numerical and entity are not decisive."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_APPLICABLE)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.UNCERTAIN

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.6, "neutral": 0.3, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.UNCERTAIN
        assert result.method == "nli"


class TestHybridComplementaryConstraints:
    """Tests for numerical COMPLEMENTARY handling."""

    def _make_numerical_result(
        self, finding: NumericalFinding, explanation: str = "test"
    ) -> NumericalResult:
        return NumericalResult(finding=finding, explanation=explanation)

    def _make_entity_result(
        self, finding: EntityFinding, explanation: str = "test"
    ) -> EntityResult:
        return EntityResult(finding=finding, explanation=explanation)

    def test_complementary_with_nli_compatible_returns_compatible(self) -> None:
        """Numerical COMPLEMENTARY + NLI COMPATIBLE -> COMPATIBLE."""
        numerical = self._make_numerical_result(NumericalFinding.COMPLEMENTARY)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.COMPATIBLE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.COMPATIBLE
        assert result.method == "nli"
        assert "complementary" in result.explanation.lower()

    def test_complementary_with_nli_conflict_returns_uncertain(self) -> None:
        """Numerical COMPLEMENTARY + NLI CONFLICT -> UNCERTAIN."""
        numerical = self._make_numerical_result(NumericalFinding.COMPLEMENTARY)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.CONFLICT

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8},
            nli_scores_q_to_e={"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.UNCERTAIN
        assert result.method == "nli"
        assert "complementary" in result.explanation.lower()

    def test_complementary_with_nli_duplicate_returns_uncertain(self) -> None:
        """Numerical COMPLEMENTARY + NLI DUPLICATE -> UNCERTAIN."""
        numerical = self._make_numerical_result(NumericalFinding.COMPLEMENTARY)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.DUPLICATE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05},
            nli_scores_q_to_e={"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.UNCERTAIN
        assert result.method == "nli"

    def test_complementary_with_nli_uncertain_returns_uncertain(self) -> None:
        """Numerical COMPLEMENTARY + NLI UNCERTAIN -> UNCERTAIN."""
        numerical = self._make_numerical_result(NumericalFinding.COMPLEMENTARY)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.UNCERTAIN

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.6, "neutral": 0.3, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.UNCERTAIN
        assert result.method == "nli"

    def test_complementary_without_nli_returns_uncertain(self) -> None:
        """Numerical COMPLEMENTARY without NLI -> UNCERTAIN."""
        numerical = self._make_numerical_result(NumericalFinding.COMPLEMENTARY)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = None

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q=None,
            nli_scores_q_to_e=None,
            similarity=0.9,
        )

        assert result.relationship == AnalysisResultType.UNCERTAIN
        assert result.method == "numerical"
        assert "complementary" in result.explanation.lower()


class TestHybridFallback:
    """Tests for fallback behavior."""

    def _make_numerical_result(
        self, finding: NumericalFinding, explanation: str = "test"
    ) -> NumericalResult:
        return NumericalResult(finding=finding, explanation=explanation)

    def _make_entity_result(
        self, finding: EntityFinding, explanation: str = "test"
    ) -> EntityResult:
        return EntityResult(finding=finding, explanation=explanation)

    def test_all_not_applicable_returns_uncertain(self) -> None:
        """All analyses NOT_APPLICABLE -> UNCERTAIN (fallback)."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_APPLICABLE)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = None

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q=None,
            nli_scores_q_to_e=None,
            similarity=0.5,
        )

        assert result.relationship == AnalysisResultType.UNCERTAIN
        assert result.method == "fallback"

    def test_numerical_uncertain_entity_not_applicable_no_nli_returns_uncertain(self) -> None:
        """Numerical UNCERTAIN + Entity NOT_APPLICABLE + no NLI -> UNCERTAIN."""
        numerical = self._make_numerical_result(NumericalFinding.UNCERTAIN)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = None

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q=None,
            nli_scores_q_to_e=None,
            similarity=0.5,
        )

        assert result.relationship == AnalysisResultType.UNCERTAIN
        assert result.method == "fallback"

    def test_numerical_not_comparable_entity_uncertain_no_nli_returns_uncertain(self) -> None:
        """Numerical NOT_COMPARABLE + Entity UNCERTAIN + no NLI -> UNCERTAIN."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_COMPARABLE)
        entity = self._make_entity_result(EntityFinding.UNCERTAIN)
        nli = None

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q=None,
            nli_scores_q_to_e=None,
            similarity=0.5,
        )

        assert result.relationship == AnalysisResultType.UNCERTAIN
        assert result.method == "fallback"


class TestHybridEvidencePreservation:
    """Tests that evidence from all analyses is preserved in hybrid findings."""

    def _make_numerical_result(
        self, finding: NumericalFinding, explanation: str = "test"
    ) -> NumericalResult:
        return NumericalResult(finding=finding, explanation=explanation)

    def _make_entity_result(
        self, finding: EntityFinding, explanation: str = "test"
    ) -> EntityResult:
        return EntityResult(finding=finding, explanation=explanation)

    def test_numerical_result_preserved_in_hybrid(self) -> None:
        """Numerical result is preserved in hybrid finding."""
        numerical = self._make_numerical_result(NumericalFinding.EQUIVALENT, "Numerical equivalent")
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.COMPATIBLE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.numerical_result is not None
        assert result.numerical_result.finding == NumericalFinding.EQUIVALENT
        assert result.numerical_result.explanation == "Numerical equivalent"

    def test_entity_result_preserved_in_hybrid(self) -> None:
        """Entity result is preserved in hybrid finding."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_APPLICABLE)
        entity = self._make_entity_result(EntityFinding.CONFLICT, "Entity conflict")
        nli = AnalysisResultType.COMPATIBLE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.9,
        )

        assert result.entity_result is not None
        assert result.entity_result.finding == EntityFinding.CONFLICT
        assert result.entity_result.explanation == "Entity conflict"

    def test_nli_classification_preserved_in_hybrid(self) -> None:
        """Original NLI classification is preserved in hybrid finding."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_APPLICABLE)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.DUPLICATE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05},
            nli_scores_q_to_e={"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05},
            similarity=0.9,
        )

        assert result.nli_classification == AnalysisResultType.DUPLICATE

    def test_nli_scores_preserved_in_hybrid(self) -> None:
        """NLI scores are preserved in hybrid finding."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_APPLICABLE)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.COMPATIBLE
        scores_e_to_q = {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1}
        scores_q_to_e = {"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1}

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q=scores_e_to_q,
            nli_scores_q_to_e=scores_q_to_e,
            similarity=0.9,
        )

        assert result.nli_scores_e_to_q == scores_e_to_q
        assert result.nli_scores_q_to_e == scores_q_to_e

    def test_similarity_preserved_in_hybrid(self) -> None:
        """Similarity score is preserved in hybrid finding."""
        numerical = self._make_numerical_result(NumericalFinding.NOT_APPLICABLE)
        entity = self._make_entity_result(EntityFinding.NOT_APPLICABLE)
        nli = AnalysisResultType.COMPATIBLE

        result = combine_analyses(
            numerical_result=numerical,
            entity_result=entity,
            nli_classification=nli,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            similarity=0.85,
        )

        assert result.similarity == 0.85


class TestCreateSemanticFindingFromHybrid:
    """Tests for creating SemanticFinding from HybridFinding."""

    def test_creates_finding_with_all_fields(self) -> None:
        """Creates SemanticFinding with all hybrid evidence."""
        hybrid = HybridFinding(
            relationship=AnalysisResultType.DUPLICATE,
            method="numerical",
            explanation="Numerical equivalent",
            similarity=0.95,
            numerical_result=NumericalResult(
                finding=NumericalFinding.EQUIVALENT, explanation="Numerical equivalent"
            ),
            entity_result=EntityResult(
                finding=EntityFinding.NOT_APPLICABLE, explanation="No entities"
            ),
            nli_classification=AnalysisResultType.COMPATIBLE,
            nli_scores_e_to_q={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
            nli_scores_q_to_e={"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
        )

        finding = create_semantic_finding_from_hybrid(
            requirement_id="REQ-0001",
            original_text="The system shall respond within 100 ms.",
            hybrid_finding=hybrid,
        )

        assert finding.requirement_id == "REQ-0001"
        assert finding.original_text == "The system shall respond within 100 ms."
        assert finding.relationship == AnalysisResultType.DUPLICATE
        assert finding.method == "numerical"
        assert finding.similarity == 0.95
        assert finding.explanation == "Numerical equivalent"
        assert finding.nli_scores_e_to_q is not None
        assert finding.nli_scores_q_to_e is not None


class TestRepositoryLevelAdmission:
    """Tests for repository-level admission recommendations."""

    def _mock_batch_nli_fn(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Mock NLI function for testing."""
        results = []
        for premise, hypothesis in pairs:
            if "not" in hypothesis and "not" not in premise:
                results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
            elif "not" in premise and "not" not in hypothesis:
                results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
            elif premise == hypothesis:
                results.append({"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05})
            elif "save" in premise and "store" in hypothesis:
                results.append({"entailment": 0.85, "neutral": 0.1, "contradiction": 0.05})
            elif "store" in premise and "save" in hypothesis:
                results.append({"entailment": 0.85, "neutral": 0.1, "contradiction": 0.05})
            elif "save" in premise and "delete" in hypothesis:
                results.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8})
            else:
                results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
        return results

    def test_admission_review_required_for_conflict(self) -> None:
        """Repository admission requires review when CONFLICT finding exists."""
        from framework.consistency import AdmissionRecommendation, analyze_requirement_semantic

        ranked_candidates = [
            ("REQ-0001", "The system shall save data.", 0.9),
        ]
        submitted_embedding = [0.1] * 384

        result = analyze_requirement_semantic(
            submitted_text="The system shall not save data.",
            submitted_embedding=submitted_embedding,
            ranked_candidates=ranked_candidates,
            nli_model_fn=self._mock_batch_nli_fn,
            repository_size=1,
            similarity_threshold=0.5,
        )

        assert result.admission_recommendation == AdmissionRecommendation.REVIEW_REQUIRED
        assert result.has_blocking_findings

    def test_admission_review_required_for_duplicate(self) -> None:
        """Repository admission requires review when DUPLICATE finding exists."""
        from framework.consistency import AdmissionRecommendation, analyze_requirement_semantic

        ranked_candidates = [
            ("REQ-0001", "The system shall save data.", 0.9),
        ]
        submitted_embedding = [0.1] * 384

        result = analyze_requirement_semantic(
            submitted_text="The system must store data.",
            submitted_embedding=submitted_embedding,
            ranked_candidates=ranked_candidates,
            nli_model_fn=self._mock_batch_nli_fn,
            repository_size=1,
            similarity_threshold=0.5,
        )

        assert result.admission_recommendation == AdmissionRecommendation.REVIEW_REQUIRED
        assert result.has_blocking_findings

    def test_admission_review_required_for_uncertain(self) -> None:
        """Repository admission requires review when UNCERTAIN finding exists."""
        from framework.consistency import AdmissionRecommendation, analyze_requirement_semantic

        def uncertain_nli_fn(pairs):
            results = []
            for premise, hypothesis in pairs:
                if "process" in premise.lower() and "handle" in hypothesis.lower():
                    results.append({"entailment": 0.6, "neutral": 0.3, "contradiction": 0.1})
                elif "handle" in premise.lower() and "process" in hypothesis.lower():
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
                else:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
            return results

        ranked_candidates = [
            ("REQ-0001", "The system shall process data quickly.", 0.9),
        ]
        submitted_embedding = [0.1] * 384

        result = analyze_requirement_semantic(
            submitted_text="The system shall handle data efficiently.",
            submitted_embedding=submitted_embedding,
            ranked_candidates=ranked_candidates,
            nli_model_fn=uncertain_nli_fn,
            repository_size=1,
            similarity_threshold=0.5,
        )

        assert result.admission_recommendation == AdmissionRecommendation.REVIEW_REQUIRED
        assert result.has_blocking_findings

    def test_admission_no_blocking_for_compatible(self) -> None:
        """Repository admission has no blocking findings when all COMPATIBLE."""
        from framework.consistency import AdmissionRecommendation, analyze_requirement_semantic

        def compatible_nli_fn(pairs):
            results = []
            for premise, hypothesis in pairs:
                if ("save" in premise and "log" in hypothesis) or (
                    "log" in premise and "save" in hypothesis
                ):
                    results.append({"entailment": 0.15, "neutral": 0.75, "contradiction": 0.1})
                else:
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})
            return results

        ranked_candidates = [
            ("REQ-0001", "The system shall save data.", 0.9),
        ]
        submitted_embedding = [0.1] * 384

        result = analyze_requirement_semantic(
            submitted_text="The system shall log user activity.",
            submitted_embedding=submitted_embedding,
            ranked_candidates=ranked_candidates,
            nli_model_fn=compatible_nli_fn,
            repository_size=1,
            similarity_threshold=0.5,
        )

        assert result.admission_recommendation == AdmissionRecommendation.NO_BLOCKING_FINDINGS
        assert not result.has_blocking_findings

    def test_multiple_findings_blocking_any_triggers_review(self) -> None:
        """Any blocking finding among multiple triggers review."""
        from framework.consistency import AdmissionRecommendation, analyze_requirement_semantic

        ranked_candidates = [
            ("REQ-0001", "The system shall save data.", 0.9),
            ("REQ-0002", "The system shall log data.", 0.85),
        ]
        submitted_embedding = [0.1] * 384

        result = analyze_requirement_semantic(
            submitted_text="The system must store data.",
            submitted_embedding=submitted_embedding,
            ranked_candidates=ranked_candidates,
            nli_model_fn=self._mock_batch_nli_fn,
            repository_size=2,
            similarity_threshold=0.5,
        )

        # REQ-0001 -> DUPLICATE (blocking), REQ-0002 -> COMPATIBLE
        assert result.admission_recommendation == AdmissionRecommendation.REVIEW_REQUIRED
        assert result.has_blocking_findings
        assert len(result.blocking_findings) >= 1


def test_integrated_hybrid_evidence_preserved() -> None:
    from framework.consistency import (
        AdmissionRecommendation,
        analyze_requirement_semantic,
    )

    def mock_nli(pairs):
        return [
            {
                "entailment": 0.05,
                "neutral": 0.05,
                "contradiction": 0.9,
            }
            for _ in pairs
        ]

    result = analyze_requirement_semantic(
        submitted_text="The system shall respond within 1000 ms.",
        submitted_embedding=[0.1] * 384,
        ranked_candidates=[("REQ-0001", "The system shall respond within 1 s.", 0.95)],
        nli_model_fn=mock_nli,
        repository_size=1,
    )

    finding = result.semantic_findings[0]

    assert finding.relationship == AnalysisResultType.DUPLICATE
    assert finding.method == "numerical"
    assert finding.nli_classification == AnalysisResultType.CONFLICT
    assert finding.numerical_result is not None
    assert finding.numerical_result.finding == NumericalFinding.EQUIVALENT
    assert finding.entity_result is not None
    assert finding.entity_result.finding == EntityFinding.NOT_APPLICABLE
    assert result.admission_recommendation == (AdmissionRecommendation.REVIEW_REQUIRED)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
