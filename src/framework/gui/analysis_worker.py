"""Analysis worker for running requirement consistency analysis in a background thread."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from framework.consistency import analyze_requirement


class AnalysisWorker(QObject):
    """Worker for running requirement consistency analysis in a background thread."""

    finished = Signal(object)  # AnalysisResult
    error = Signal(str)  # error message

    def __init__(
        self,
        submitted_text: str,
        existing_requirements: list[tuple[str, str]],
    ) -> None:
        super().__init__()
        self._submitted_text = submitted_text
        self._existing_requirements = existing_requirements

    def run(self) -> None:
        """Run the analysis."""
        try:
            result = analyze_requirement(self._submitted_text, self._existing_requirements)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))
