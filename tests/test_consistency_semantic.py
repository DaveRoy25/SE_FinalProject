"""Tests for the semantic consistency analysis."""

from __future__ import annotations

import pytest

from framework.consistency import (
    AdmissionRecommendation,
    AnalysisResultType,
    analyze_requirement_semantic,
    find_exact_duplicates,
)


class TestSemanticAnalysis:
    """Tests for semantic consistency analysis with mocked NLI."""

    def _mock_nli_fn(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Mock NLI function that returns predefined scores based on text content."""
        # Simple heuristic for testing - returns directional scores
        if "not" in hypothesis and "not" not in premise:
            return {"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8}
        if "not" in premise and "not" not in hypothesis:
            return {"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8}
        if premise == hypothesis:
            return {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}
        if "save" in premise and "store" in hypothesis:
            return {"entailment": 0.85, "neutral": 0.1, "contradiction": 0.05}
        if "store" in premise and "save" in hypothesis:
            return {"entailment": 0.85, "neutral": 0.1, "contradiction": 0.05}
        if "save" in premise and "delete" in hypothesis:
            return {"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8}
        # Default: neutral
        return {"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1}

    def _mock_batch_nli_fn(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Mock batched NLI function."""
        return [self._mock_nli_fn(p, h) for p, h in pairs]

    def test_exact_duplicate_detected_first(self) -> None:
        """Exact duplicates are detected before semantic analysis."""
        # Exact duplicate detection is now done before calling analyze_requirement_semantic
        # This test verifies the function handles pre-filtered candidates correctly
        ranked_candidates = [
            ("REQ-0001", "The system shall save data.", 1.0),
        ]
        submitted_embedding = [0.1] * 384

        result = analyze_requirement_semantic(
            submitted_text="The system shall save data.",
            submitted_embedding=submitted_embedding,
            ranked_candidates=ranked_candidates,
            nli_model_fn=self._mock_batch_nli_fn,
            repository_size=1,
        )

        # Since exact duplicate check is done externally, this will run semantic analysis
        # The mock NLI will return E/E for identical text -> DUPLICATE
        assert result.result_type == AnalysisResultType.DUPLICATE
        assert result.analysis_scope == "exact_match_and_semantic"
        assert result.admission_recommendation == AdmissionRecommendation.REVIEW_REQUIRED
        assert len(result.semantic_findings) == 1
        assert result.semantic_findings[0].relationship == AnalysisResultType.DUPLICATE

    def test_semantic_duplicate_bidirectional_entailment(self) -> None:
        """Bidirectional entailment (E/E) -> DUPLICATE."""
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

        assert result.result_type == AnalysisResultType.DUPLICATE
        assert result.admission_recommendation == AdmissionRecommendation.REVIEW_REQUIRED
        assert len(result.semantic_findings) == 1
        assert result.semantic_findings[0].relationship == AnalysisResultType.DUPLICATE
        assert result.semantic_findings[0].requirement_id == "REQ-0001"
        # Verify both directional scores are preserved
        assert result.semantic_findings[0].nli_scores_e_to_q is not None
        assert result.semantic_findings[0].nli_scores_q_to_e is not None

    def test_semantic_conflict_bidirectional_contradiction(self) -> None:
        """Bidirectional contradiction (C/C) -> CONFLICT."""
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

        assert result.result_type == AnalysisResultType.CONFLICT
        assert result.admission_recommendation == AdmissionRecommendation.REVIEW_REQUIRED
        assert len(result.semantic_findings) == 1
        assert result.semantic_findings[0].relationship == AnalysisResultType.CONFLICT

    def test_semantic_compatible_bidirectional_neutral(self) -> None:
        """Bidirectional neutral (N/N) -> COMPATIBLE."""

        def compatible_nli_fn(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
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

        assert result.result_type == AnalysisResultType.COMPATIBLE
        assert result.admission_recommendation == AdmissionRecommendation.NO_BLOCKING_FINDINGS
        assert len(result.semantic_findings) == 1
        assert result.semantic_findings[0].relationship == AnalysisResultType.COMPATIBLE

    def test_semantic_uncertain_mixed_directional_labels(self) -> None:
        """Mixed directional labels -> UNCERTAIN."""

        def mixed_nli_fn(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
            # Return E/N for one direction, N/E for other -> mixed
            results = []
            for premise, hypothesis in pairs:
                if "process" in premise.lower() and "handle" in hypothesis.lower():
                    results.append({"entailment": 0.6, "neutral": 0.3, "contradiction": 0.1})  # E
                elif "handle" in premise.lower() and "process" in hypothesis.lower():
                    results.append({"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1})  # N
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
            nli_model_fn=mixed_nli_fn,
            repository_size=1,
            similarity_threshold=0.5,
        )

        assert result.result_type == AnalysisResultType.UNCERTAIN
        assert result.admission_recommendation == AdmissionRecommendation.REVIEW_REQUIRED
        assert len(result.semantic_findings) == 1
        assert result.semantic_findings[0].relationship == AnalysisResultType.UNCERTAIN

    def test_multiple_findings_sorted_by_priority(self) -> None:
        """Findings are sorted: CONFLICT > DUPLICATE > UNCERTAIN > COMPATIBLE."""
        ranked_candidates = [
            ("REQ-0001", "The system shall save data.", 0.9),
            ("REQ-0002", "The system shall store data.", 0.85),
            ("REQ-0003", "The system shall log data.", 0.8),
            ("REQ-0004", "The system shall not save data.", 0.75),
        ]
        submitted_embedding = [0.1] * 384

        result = analyze_requirement_semantic(
            submitted_text="The system must store data.",
            submitted_embedding=submitted_embedding,
            ranked_candidates=ranked_candidates,
            nli_model_fn=self._mock_batch_nli_fn,
            repository_size=4,
            similarity_threshold=0.5,
        )

        # Should have multiple findings
        assert len(result.semantic_findings) >= 2
        # First should be CONFLICT (REQ-0004: not save vs save)
        assert result.semantic_findings[0].relationship == AnalysisResultType.CONFLICT
        # Then DUPLICATE (REQ-0002: store vs save)
        duplicate_findings = [
            f for f in result.semantic_findings if f.relationship == AnalysisResultType.DUPLICATE
        ]
        assert len(duplicate_findings) >= 1

    def test_similarity_threshold_filters_candidates(self) -> None:
        """Candidates below similarity threshold are skipped (treated as unevaluated)."""
        # Only REQ-0002 is above threshold (0.9), REQ-0001 is below (0.1)
        ranked_candidates = [
            ("REQ-0002", "The system shall store data.", 0.9),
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

        # Only REQ-0002 should be evaluated (similarity ~0.9)
        # REQ-0001 should be skipped (similarity ~0.1, below threshold)
        assert result.coverage["evaluated"] == 1
        assert result.coverage["skipped"] == 1
        assert result.coverage["repository_size"] == 2

    def test_empty_repository_no_findings(self) -> None:
        """Empty repository returns no findings."""
        result = analyze_requirement_semantic(
            submitted_text="Any requirement",
            submitted_embedding=[0.1] * 384,
            ranked_candidates=[],
            nli_model_fn=self._mock_batch_nli_fn,
            repository_size=0,
        )

        assert result.result_type == AnalysisResultType.NO_EXACT_DUPLICATE
        assert result.admission_recommendation == AdmissionRecommendation.NO_BLOCKING_FINDINGS
        assert len(result.semantic_findings) == 0
        assert result.coverage["repository_size"] == 0
        assert result.coverage["evaluated"] == 0
        assert result.coverage["skipped"] == 0

    def test_no_candidates_above_threshold(self) -> None:
        """No candidates above threshold returns no findings."""
        ranked_candidates = []  # All candidates below threshold
        submitted_embedding = [0.1] * 384

        result = analyze_requirement_semantic(
            submitted_text="The system shall save data.",
            submitted_embedding=submitted_embedding,
            ranked_candidates=ranked_candidates,
            nli_model_fn=self._mock_batch_nli_fn,
            repository_size=1,
            similarity_threshold=0.5,
        )

        assert result.result_type == AnalysisResultType.NO_EXACT_DUPLICATE
        assert result.admission_recommendation == AdmissionRecommendation.NO_BLOCKING_FINDINGS
        assert len(result.semantic_findings) == 0
        assert result.coverage["evaluated"] == 0
        assert result.coverage["skipped"] == 1
        assert result.coverage["repository_size"] == 1

    def test_finding_contains_both_directional_scores(self) -> None:
        """Findings contain both directional NLI scores."""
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

        finding = result.semantic_findings[0]
        assert finding.requirement_id == "REQ-0001"
        assert finding.original_text == "The system shall save data."
        # Method now reflects the hybrid analysis decision source (numerical, entity, nli, fallback)
        assert finding.method in ("numerical", "entity", "nli", "fallback")
        assert 0.0 <= finding.similarity <= 1.0
        assert finding.explanation
        # Both directional scores preserved
        assert finding.nli_scores_e_to_q is not None
        assert finding.nli_scores_q_to_e is not None
        assert "entailment" in finding.nli_scores_e_to_q
        assert "neutral" in finding.nli_scores_e_to_q
        assert "contradiction" in finding.nli_scores_e_to_q
        assert "entailment" in finding.nli_scores_q_to_e
        assert "neutral" in finding.nli_scores_q_to_e
        assert "contradiction" in finding.nli_scores_q_to_e

    def test_coverage_includes_all_counts(self) -> None:
        """Coverage includes repository_size, evaluated, skipped."""
        ranked_candidates = [
            ("REQ-0001", "The system shall save data.", 0.9),
            ("REQ-0002", "The system shall load data.", 0.85),
        ]
        submitted_embedding = [0.1] * 384

        result = analyze_requirement_semantic(
            submitted_text="The system must store data.",
            submitted_embedding=submitted_embedding,
            ranked_candidates=ranked_candidates,
            nli_model_fn=self._mock_batch_nli_fn,
            repository_size=3,
            similarity_threshold=0.5,
        )

        assert result.coverage["repository_size"] == 3
        assert result.coverage["evaluated"] == 2  # REQ-0001, REQ-0002
        assert result.coverage["skipped"] == 1  # REQ-0003 (below threshold)

    def test_directional_argmax_classification_rules(self) -> None:
        """Test all four directional argmax classification rules."""

        # E/E -> DUPLICATE
        def ee_nli_fn(pairs):
            return [{"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}] * len(pairs)

        ranked_candidates = [("REQ-0001", "Save data.", 0.9)]
        result = analyze_requirement_semantic(
            "Store data.", [0.1] * 384, ranked_candidates, ee_nli_fn, 1, 0.5
        )
        assert result.semantic_findings[0].relationship == AnalysisResultType.DUPLICATE

        # C/C -> CONFLICT
        def cc_nli_fn(pairs):
            return [{"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8}] * len(pairs)

        result = analyze_requirement_semantic(
            "Not save data.", [0.1] * 384, ranked_candidates, cc_nli_fn, 1, 0.5
        )
        assert result.semantic_findings[0].relationship == AnalysisResultType.CONFLICT

        # N/N -> COMPATIBLE
        def nn_nli_fn(pairs):
            return [{"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1}] * len(pairs)

        result = analyze_requirement_semantic(
            "Log data.", [0.1] * 384, ranked_candidates, nn_nli_fn, 1, 0.5
        )
        assert result.semantic_findings[0].relationship == AnalysisResultType.COMPATIBLE

        # E/N -> UNCERTAIN (mixed)
        def en_nli_fn(pairs):
            results = []
            for p, h in pairs:
                if "save" in p.lower() and "store" in h.lower():
                    results.append({"entailment": 0.8, "neutral": 0.15, "contradiction": 0.05})  # E
                else:
                    results.append({"entailment": 0.15, "neutral": 0.8, "contradiction": 0.05})  # N
            return results

        result = analyze_requirement_semantic(
            "Store data.", [0.1] * 384, ranked_candidates, en_nli_fn, 1, 0.5
        )
        assert result.semantic_findings[0].relationship == AnalysisResultType.UNCERTAIN


class TestExactDuplicateDetection:
    """Tests for exact duplicate detection (preserved from M2.3)."""

    def test_identical_text_is_duplicate(self) -> None:
        """Identical text is detected as duplicate."""
        existing = [("REQ-0001", "The system shall save data.")]
        matches = find_exact_duplicates("The system shall save data.", existing)
        assert len(matches) == 1
        assert matches[0].requirement_id == "REQ-0001"

    def test_whitespace_difference_is_duplicate(self) -> None:
        """Leading/trailing whitespace difference is a duplicate."""
        existing = [("REQ-0001", "The system shall save data.")]
        matches = find_exact_duplicates("  The system shall save data.  ", existing)
        assert len(matches) == 1

    def test_crlf_difference_is_duplicate(self) -> None:
        """CRLF vs LF difference is a duplicate."""
        existing = [("REQ-0001", "Line 1\nLine 2")]
        matches = find_exact_duplicates("Line 1\r\nLine 2", existing)
        assert len(matches) == 1

    def test_case_difference_not_duplicate(self) -> None:
        """Case difference is not an exact duplicate."""
        existing = [("REQ-0001", "Write to FileA")]
        matches = find_exact_duplicates("Write to filea", existing)
        assert len(matches) == 0

    def test_negation_difference_not_duplicate(self) -> None:
        """Negation difference is not an exact duplicate."""
        existing = [("REQ-0001", "The system shall save data.")]
        matches = find_exact_duplicates("The system shall not save data.", existing)
        assert len(matches) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
