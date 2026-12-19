"""Requirements page widget for the Requirements Manager GUI."""

from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from framework.consistency import (
    AdmissionRecommendation,
    AnalysisResult,
    AnalysisResultType,
)
from framework.embedding_cache import EmbeddingCacheManager
from framework.gui.analysis_widgets import LoadingIndicator, ResultPanel
from framework.gui.analysis_worker import AnalysisWorker
from framework.gui.styles import (
    CONTENT_PANEL_STYLE,
    DANGER_BUTTON_STYLE,
    LIST_WIDGET_STYLE,
    PRIMARY_BUTTON_STYLE,
    REQUIREMENTS_COUNT_LABEL_STYLE,
    REQUIREMENTS_INPUT_LABEL_STYLE,
    REQUIREMENTS_STATUS_LABEL_STYLE,
    TEXT_EDIT_STYLE,
)
from framework.requirements_manager import RequirementManager
from framework.storage import DatabaseError, ProjectStorage, ProjectStorageError


class RequirementsPage(QWidget):
    """Requirements management page with input, list, and feedback."""

    requirement_added = Signal(str)

    def __init__(
        self,
        manager: RequirementManager,
        storage: ProjectStorage | None = None,
        embedding_cache_manager: EmbeddingCacheManager | None = None,
    ) -> None:
        super().__init__()
        self._manager = manager
        self._storage = storage
        self._embedding_cache_manager = embedding_cache_manager
        self._analysis_thread: QThread | None = None
        self._analysis_worker: AnalysisWorker | None = None
        self._pending_text: str = ""
        self._analysis_active: bool = False
        self._last_analysis_result: AnalysisResult | None = None
        self._setup_ui()
        self._connect_signals()
        self._refresh_requirements_list()

    def _setup_ui(self) -> None:
        """Set up the requirements page UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(16)
        layout.setContentsMargins(20, 20, 20, 20)  # Consistent outer margins

        # Input panel
        input_panel = QFrame()
        input_panel.setObjectName("inputPanel")
        input_panel.setStyleSheet(CONTENT_PANEL_STYLE)
        input_layout = QVBoxLayout(input_panel)
        input_layout.setSpacing(12)
        input_layout.setContentsMargins(20, 16, 20, 16)

        # Label above input
        input_label = QLabel("New Requirement")
        input_label.setStyleSheet(REQUIREMENTS_INPUT_LABEL_STYLE)
        input_layout.addWidget(input_label)

        # Text input
        self._requirement_input = QTextEdit()
        self._requirement_input.setPlaceholderText(
            "Enter a natural-language requirement...\n"
            "Example: The system shall validate user input before processing."
        )
        self._requirement_input.setFixedHeight(72)
        self._requirement_input.setStyleSheet(TEXT_EDIT_STYLE)
        input_layout.addWidget(self._requirement_input)

        # Add button - right aligned
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        self._add_button = QPushButton("Analyze Requirement")
        self._add_button.setFixedHeight(36)
        self._add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_button.setStyleSheet(PRIMARY_BUTTON_STYLE)
        button_layout.addWidget(self._add_button)
        input_layout.addLayout(button_layout)

        layout.addWidget(input_panel)

        # Loading indicator
        self._loading_indicator = LoadingIndicator()
        layout.addWidget(self._loading_indicator)

        # Result panel
        self._result_panel = ResultPanel()
        self._result_panel.edit_requested.connect(self._on_edit_requested)
        self._result_panel.discard_requested.connect(self._on_discard_requested)
        self._result_panel.approve_requested.connect(self._on_approve_requested)
        layout.addWidget(self._result_panel)

        # Requirements list panel
        list_panel = QFrame()
        list_panel.setObjectName("listPanel")
        list_panel.setStyleSheet(CONTENT_PANEL_STYLE)
        list_layout = QVBoxLayout(list_panel)
        list_layout.setSpacing(12)
        list_layout.setContentsMargins(20, 16, 20, 16)

        # List header with count on right
        list_header = QHBoxLayout()
        list_header.setSpacing(12)

        list_label = QLabel("Requirements")
        list_label.setStyleSheet(REQUIREMENTS_INPUT_LABEL_STYLE)
        list_header.addWidget(list_label)

        list_header.addStretch()

        self._count_label = QLabel("0 requirements")
        self._count_label.setStyleSheet(REQUIREMENTS_COUNT_LABEL_STYLE)
        list_header.addWidget(self._count_label)

        # Delete button - initially disabled
        self._delete_button = QPushButton("Delete")
        self._delete_button.setFixedHeight(28)
        self._delete_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._delete_button.setStyleSheet(DANGER_BUTTON_STYLE)
        self._delete_button.setEnabled(False)
        list_header.addWidget(self._delete_button)

        list_layout.addLayout(list_header)

        # Requirements list
        self._requirements_list = QListWidget()
        self._requirements_list.setStyleSheet(LIST_WIDGET_STYLE)
        self._requirements_list.setAlternatingRowColors(False)
        self._requirements_list.setWordWrap(True)
        self._requirements_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        list_layout.addWidget(self._requirements_list, 1)

        layout.addWidget(list_panel, 1)

        # Status bar
        self._status_label = QLabel("Ready")
        self._status_label.setStyleSheet(REQUIREMENTS_STATUS_LABEL_STYLE)
        layout.addWidget(self._status_label)

    def _connect_signals(self) -> None:
        """Connect UI signals to handlers."""
        self._add_button.clicked.connect(self._on_add_requirement)
        self._requirement_input.textChanged.connect(self._on_text_changed)
        self._requirements_list.itemSelectionChanged.connect(self._on_selection_changed)
        self._delete_button.clicked.connect(self._on_delete_requirement)

    def _on_text_changed(self) -> None:
        """Update status when text changes (only when not analyzing)."""
        if self._analysis_active:
            return
        # Clear pending analysis when input changes
        self._pending_text = ""
        self._last_analysis_result = None
        # Invalidate stale duplicate results when user manually changes text
        if self._result_panel.isVisible():
            self._result_panel.hide()
        text = self._requirement_input.toPlainText().strip()
        if text:
            self._status_label.setText(f"Ready to analyze requirement ({len(text)} characters)")
        else:
            self._status_label.setText("Ready")

    def _on_add_requirement(self) -> None:
        """Handle Add Requirement button click - start analysis."""
        text = self._requirement_input.toPlainText().strip()

        if not text:
            QMessageBox.warning(
                self,
                "Invalid Input",
                "Please enter a requirement before adding.",
                QMessageBox.StandardButton.Ok,
            )
            return

        # Prevent overlapping submissions
        if self._analysis_active:
            return

        # Capture the submitted text and existing requirements for analysis
        self._pending_text = text
        self._last_analysis_result = None
        try:
            existing_reqs = [(req.id, req.text) for req in self._manager.get_requirements()]
        except (DatabaseError, ProjectStorageError) as e:
            self._result_panel.show_error(f"Could not retrieve existing requirements:\n{e}")
            self._status_label.setText("Failed to retrieve requirements")
            return

        # Disable input controls during analysis
        self._set_analysis_state(True)

        # Start analysis in background thread
        # Ensure any previous thread/worker references are cleared before creating new ones
        self._analysis_thread = QThread()
        self._analysis_worker = AnalysisWorker(
            text, existing_reqs, self._storage, self._embedding_cache_manager
        )
        self._analysis_worker.moveToThread(self._analysis_thread)

        # Connect thread finished to worker deleteLater BEFORE starting thread
        self._analysis_thread.finished.connect(self._analysis_worker.deleteLater)
        self._analysis_thread.started.connect(self._analysis_worker.run)
        self._analysis_worker.finished.connect(self._on_analysis_finished)
        self._analysis_worker.error.connect(self._on_analysis_error)
        self._analysis_worker.finished.connect(self._analysis_thread.quit)
        self._analysis_worker.error.connect(self._analysis_thread.quit)
        self._analysis_thread.finished.connect(self._cleanup_analysis_thread)

        self._analysis_thread.start()

    def _set_analysis_state(self, analyzing: bool) -> None:
        """Update UI state for analysis in progress."""
        self._analysis_active = analyzing
        self._add_button.setEnabled(not analyzing)
        self._requirement_input.setEnabled(not analyzing)
        # Disable delete button during analysis
        self._delete_button.setEnabled(
            not analyzing and len(self._requirements_list.selectedItems()) > 0
        )
        if analyzing:
            self._loading_indicator.start_animation()
        else:
            self._loading_indicator.stop_animation()
        self._result_panel.setVisible(False)

        if analyzing:
            self._status_label.setText("Analyzing requirement...")
        else:
            self._status_label.setText("Ready")

    def _on_analysis_finished(self, result: AnalysisResult) -> None:
        """Handle analysis completion."""
        # Store the analysis result for approval guards
        self._last_analysis_result = result

        # Keep analysis_active True until cleanup is complete
        # Process result while still in analysis state
        if (
            result.result_type == AnalysisResultType.DUPLICATE
            and result.analysis_scope == "exact_match_only"
        ):
            # Exact duplicate - don't save, show result with edit/discard actions
            self._result_panel.show_duplicate_result(result)
            self._status_label.setText("Duplicate requirement detected")
        elif result.admission_recommendation == AdmissionRecommendation.REVIEW_REQUIRED:
            # Semantic analysis found blocking findings - show for review
            self._result_panel.show_semantic_result(result)
            self._status_label.setText("Requirement needs review")
        elif result.admission_recommendation == AdmissionRecommendation.NO_BLOCKING_FINDINGS:
            # No blocking findings - show for approval
            self._result_panel.show_semantic_result(result)
            self._status_label.setText("No blocking findings - ready for approval")
        else:
            # Analysis failed or unexpected state - show error
            self._result_panel.show_error(
                f"Analysis completed with unexpected state: {result.result_type.value}"
            )
            self._status_label.setText("Analysis failed")

    def _on_analysis_error(self, error_message: str) -> None:
        """Handle analysis error - never fall back to exact-only approval."""
        # Keep analysis_active True until cleanup is complete
        self._result_panel.show_error(f"Analysis failed: {error_message}")
        self._status_label.setText("Analysis failed")
        # Clear pending text and analysis result to prevent approval with failed analysis
        self._pending_text = ""
        self._last_analysis_result = None

    def _cleanup_analysis_thread(self) -> None:
        """Clean up thread after analysis."""
        # Worker is deleted via thread.finished -> worker.deleteLater connection
        if self._analysis_worker:
            self._analysis_worker = None
        # Clean up thread
        if self._analysis_thread:
            self._analysis_thread.deleteLater()
            self._analysis_thread = None
        # Now analysis is fully complete - update state
        self._analysis_active = False
        self._add_button.setEnabled(True)
        self._requirement_input.setEnabled(True)
        self._loading_indicator.stop_animation()
        self._on_selection_changed()
        # Don't reset status here - let the result panel handle it

    def _on_approve_requested(self) -> None:
        """Handle Approve & Save action - persist the requirement."""
        self._save_and_refresh()

    def _save_and_refresh(self) -> None:
        """Save the requirement and its embedding atomically.

        Approval guards:
        - Successful analysis completed (result exists)
        - NO_BLOCKING_FINDINGS admission recommendation
        - Submitted text unchanged since analysis
        - No active analysis in progress
        """
        # Approval guard: check analysis state
        if not hasattr(self, "_last_analysis_result") or self._last_analysis_result is None:
            self._result_panel.show_error("No analysis result available. Please analyze first.")
            self._status_label.setText("No analysis result")
            return

        result = self._last_analysis_result

        # Approval guard: successful analysis
        if (
            result.result_type == AnalysisResultType.DUPLICATE
            and result.analysis_scope == "exact_match_only"
        ):
            self._result_panel.show_error("Cannot approve exact duplicate requirement.")
            self._status_label.setText("Exact duplicate - cannot approve")
            return

        # Approval guard: NO_BLOCKING_FINDINGS
        if result.admission_recommendation != AdmissionRecommendation.NO_BLOCKING_FINDINGS:
            self._result_panel.show_error(
                "Cannot approve requirement with blocking findings. "
                "Please review or edit the requirement."
            )
            self._status_label.setText("Blocking findings present - cannot approve")
            return

        # Approval guard: submitted text unchanged
        current_text = self._requirement_input.toPlainText().strip()
        if current_text != self._pending_text:
            self._result_panel.show_error(
                "Requirement text has been modified since analysis. "
                "Please re-analyze before approving."
            )
            self._status_label.setText("Text modified - re-analyze required")
            return

        # Approval guard: no active analysis
        if self._analysis_active:
            self._result_panel.show_error("Analysis in progress. Please wait.")
            self._status_label.setText("Analysis in progress")
            return

        # Approval guard: embedding must be available from analysis
        if result.submitted_embedding is None:
            self._result_panel.show_error(
                "No embedding available from analysis. Please re-analyze."
            )
            self._status_label.setText("Missing embedding - re-analyze required")
            return

        requirement = None
        try:
            import numpy as np

            embedding = np.array(result.submitted_embedding, dtype=np.float32)

            # Use RequirementManager's atomic method for requirement + embedding
            requirement = self._manager.add_requirement_with_embedding(
                text=self._pending_text,
                embedding=embedding,
            )

            # Invalidate the cache so the next analysis rebuilds the index
            if self._embedding_cache_manager:
                self._embedding_cache_manager.invalidate()

        except ValueError as e:
            # Validation error - keep input, show error
            self._result_panel.show_error(str(e))
            self._status_label.setText("Invalid requirement")
            return
        except (DatabaseError, ProjectStorageError) as e:
            # Storage error - preserve input, show meaningful error
            # Clear pending analysis state but preserve user input
            self._last_analysis_result = None
            self._result_panel.show_error(f"Could not save requirement to database:\n{e}")
            self._status_label.setText("Failed to save requirement")
            return
        except Exception as e:
            # Any other error - rollback handled by storage transaction
            import traceback

            traceback.print_exc()
            # Clear pending analysis state but preserve user input
            self._last_analysis_result = None
            self._result_panel.show_error(
                f"Failed to save requirement and embedding atomically:\n{e}"
            )
            self._status_label.setText("Failed to save requirement")
            return

        # Clear input and pending state only after successful save
        self._requirement_input.clear()
        self._pending_text = ""
        self._last_analysis_result = None

        # Refresh the display
        try:
            self._refresh_requirements_list()
        except Exception as e:
            # Refresh failed but requirement was saved
            self._result_panel.show_warning(
                f"Requirement {requirement.id} was saved successfully, "
                f"but the display could not be refreshed:\n{e}\n\n"
                "The requirement will appear after restarting the application."
            )
            self._status_label.setText(f"Saved {requirement.id} (display refresh failed)")
            return

        # Success - show result
        self._result_panel.show_no_exact_duplicate_result(
            AnalysisResult(
                result_type=AnalysisResultType.NO_EXACT_DUPLICATE,
                analysis_scope="exact_match_and_semantic",
                matching_requirements=(),
                explanation=f"Requirement {requirement.id} added successfully.",
                admission_recommendation=AdmissionRecommendation.NO_BLOCKING_FINDINGS,
            )
        )
        self._status_label.setText(f"Added requirement {requirement.id}")
        self.requirement_added.emit(requirement.id)

    def _on_edit_requested(self) -> None:
        """Handle Edit Requirement action - restore text for editing."""
        self._requirement_input.setPlainText(self._pending_text)
        self._requirement_input.setFocus()
        self._result_panel.setVisible(False)
        # Clear analysis result since text is being edited
        self._last_analysis_result = None
        self._status_label.setText(f"Editing requirement ({len(self._pending_text)} characters)")

    def _on_discard_requested(self) -> None:
        """Handle Discard action - clear pending submission."""
        self._pending_text = ""
        self._requirement_input.clear()
        self._result_panel.setVisible(False)
        # Clear analysis result on discard
        self._last_analysis_result = None
        self._status_label.setText("Ready")

    def _on_selection_changed(self) -> None:
        """Handle selection change in requirements list."""
        has_selection = len(self._requirements_list.selectedItems()) > 0
        self._delete_button.setEnabled(has_selection and not self._analysis_active)

    def _on_delete_requirement(self) -> None:
        """Handle Delete button click - show confirmation and delete requirement."""
        selected_items = self._requirements_list.selectedItems()
        if not selected_items:
            return

        # Prevent deletion during analysis
        if self._analysis_active:
            QMessageBox.warning(
                self,
                "Cannot Delete",
                "Cannot delete requirement while consistency analysis is running.",
                QMessageBox.StandardButton.Ok,
            )
            return

        item = selected_items[0]
        display_text = item.data(Qt.ItemDataRole.DisplayRole)
        # Extract requirement ID from display text (format: "REQ-XXXX  —  text")
        req_id = display_text.split("  —  ")[0] if "  —  " in display_text else display_text

        # Get the full requirement text for confirmation
        requirement = self._manager.get_requirement_by_id(req_id)
        if requirement is None:
            QMessageBox.warning(
                self,
                "Requirement Not Found",
                f"Requirement {req_id} no longer exists.",
                QMessageBox.StandardButton.Ok,
            )
            self._refresh_requirements_list()
            return

        # Show confirmation dialog
        reply = QMessageBox.question(
            self,
            "Confirm Deletion",
            f"Are you sure you want to delete requirement {req_id}?\n\n"
            f"Text: {requirement.text}\n\n"
            "This action cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply != QMessageBox.StandardButton.Yes:
            # User cancelled - do nothing
            return

        # Attempt deletion
        try:
            deleted = self._manager.delete_requirement(req_id)
            if not deleted:
                QMessageBox.warning(
                    self,
                    "Deletion Failed",
                    f"Requirement {req_id} could not be deleted (not found).",
                    QMessageBox.StandardButton.Ok,
                )
                return

            # Invalidate the embedding cache so it will be lazily reconstructed
            if self._embedding_cache_manager:
                self._embedding_cache_manager.invalidate()

            # Clear pending analysis results and disable approval
            self._last_analysis_result = None
            self._result_panel.setVisible(False)

            # Refresh the requirements list and count
            self._refresh_requirements_list()

            self._status_label.setText(f"Deleted requirement {req_id}")

        except (DatabaseError, ProjectStorageError) as e:
            # Database failure - do not remove from GUI, show error
            QMessageBox.critical(
                self,
                "Deletion Failed",
                f"Could not delete requirement {req_id}:\n{e}\n\n"
                "The requirement has not been removed.",
                QMessageBox.StandardButton.Ok,
            )
            self._status_label.setText(f"Failed to delete {req_id}")
        except Exception as e:
            # Any other error - do not remove from GUI
            import traceback

            traceback.print_exc()
            QMessageBox.critical(
                self,
                "Deletion Failed",
                f"Unexpected error deleting requirement {req_id}:\n{e}\n\n"
                "The requirement has not been removed.",
                QMessageBox.StandardButton.Ok,
            )
            self._status_label.setText(f"Failed to delete {req_id}")

    def _refresh_requirements_list(self) -> None:
        """Refresh the requirements list display."""
        # Fetch requirements once to avoid repeated queries
        requirements = self._manager.get_requirements()

        self._requirements_list.clear()

        for req in requirements:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.DisplayRole, f"{req.id}  —  {req.text}")
            item.setToolTip(f"ID: {req.id}\nText: {req.text}")
            self._requirements_list.addItem(item)

        count = len(requirements)
        self._count_label.setText(f"{count} requirement{'s' if count != 1 else ''}")
        if count == 0:
            self._status_label.setText("No requirements yet")
        else:
            self._status_label.setText(f"{count} requirement{'s' if count != 1 else ''} in list")

    def closeEvent(self, event) -> None:
        """Handle widget close - ensure thread cleanup."""
        if self._analysis_thread is not None and self._analysis_thread.isRunning():
            self._analysis_thread.quit()
            self._analysis_thread.wait(1000)
        super().closeEvent(event)

    def is_analysis_active(self) -> bool:
        """Return True if analysis is currently running."""
        return self._analysis_active
