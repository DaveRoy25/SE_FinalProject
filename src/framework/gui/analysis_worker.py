"""Analysis worker for running requirement consistency analysis in a background thread."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from framework.consistency import (
    AdmissionRecommendation,
    AnalysisResult,
    AnalysisResultType,
    analyze_requirement_semantic,
    find_exact_duplicates,
)
from framework.embedding import encode_text
from framework.embedding_cache import EmbeddingCacheManager
from framework.nli import predict_nli_batch
from framework.storage import ProjectStorage


class AnalysisWorker(QObject):
    """Worker for running requirement consistency analysis in a background thread."""

    finished = Signal(object)  # AnalysisResult
    error = Signal(str)  # error message

    def __init__(
        self,
        submitted_text: str,
        existing_requirements: list[tuple[str, str]],
        storage: ProjectStorage | None = None,
        embedding_cache_manager: EmbeddingCacheManager | None = None,
    ) -> None:
        super().__init__()
        self._submitted_text = submitted_text
        self._existing_requirements = existing_requirements
        self._storage = storage
        self._embedding_cache_manager = embedding_cache_manager

    def run(self) -> None:
        """Run the analysis."""
        try:
            # If we have storage and embedding cache manager, run full semantic analysis
            if self._storage and self._embedding_cache_manager:
                result = self._run_semantic_analysis()
            else:
                # No cache manager available - semantic analysis not possible
                # A cache manager should always be available for an open project.
                raise RuntimeError(
                    "Embedding cache manager not available. "
                    "Semantic analysis requires a valid project with embedding cache."
                )

            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))

    def _run_semantic_analysis(self) -> AnalysisResult:
        """Run full semantic consistency analysis using EmbeddingCacheManager public API."""
        # Stage 1: Exact duplicate detection against entire repository
        exact_matches = find_exact_duplicates(self._submitted_text, self._existing_requirements)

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

        # Stage 2: Encode the submitted text
        submitted_embedding = encode_text(self._submitted_text)

        # Get the embedding index from the cache manager using initialize()
        # Rebuild the index if it was invalidated after saving a requirement.
        embedding_index = self._embedding_cache_manager.initialize()

        # Verify ranked index IDs match repository IDs before filtering candidates
        embedding_index.verify_ids_match_repository()

        # Use rank_similarities to get ranked candidates (already filtered by threshold)
        similarity_threshold = 0.5
        ranked = embedding_index.rank_similarities(submitted_embedding)

        # Filter by similarity threshold and get texts
        ranked_candidates = []
        for req_id, sim in ranked:
            if sim >= similarity_threshold:
                text = self._get_requirement_text(req_id)
                if text:
                    ranked_candidates.append((req_id, text, float(sim)))

        # Sort by descending similarity, then ascending req_id for deterministic tie-breaking
        ranked_candidates.sort(key=lambda x: (-x[2], x[0]))

        # Stage 3: Run semantic analysis with pre-ranked candidates
        repository_size = len(self._existing_requirements)

        result = analyze_requirement_semantic(
            submitted_text=self._submitted_text,
            submitted_embedding=submitted_embedding.tolist(),
            ranked_candidates=ranked_candidates,
            nli_model_fn=predict_nli_batch,
            repository_size=repository_size,
            similarity_threshold=similarity_threshold,
        )

        # Attach the submitted embedding to the result for reuse during approval
        # This avoids re-encoding on the GUI thread
        return AnalysisResult(
            result_type=result.result_type,
            analysis_scope=result.analysis_scope,
            matching_requirements=result.matching_requirements,
            explanation=result.explanation,
            admission_recommendation=result.admission_recommendation,
            semantic_findings=result.semantic_findings,
            coverage=result.coverage,
            submitted_embedding=submitted_embedding.tolist(),
        )

    def _get_requirement_text(self, requirement_id: str) -> str:
        """Get requirement text by ID from existing requirements."""
        for req_id, text in self._existing_requirements:
            if req_id == requirement_id:
                return text
        return ""
