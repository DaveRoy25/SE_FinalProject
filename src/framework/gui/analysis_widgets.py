"""Analysis result widgets for the Requirements Manager GUI."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from framework.consistency import AnalysisResult, SemanticFinding
from framework.gui.styles import (
    CONTENT_PANEL_STYLE,
    PRIMARY_BUTTON_STYLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)


class ResultPanel(QFrame):
    """Panel for displaying analysis results with actions."""

    edit_requested = Signal()
    discard_requested = Signal()
    approve_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("resultPanel")
        self.setStyleSheet(CONTENT_PANEL_STYLE)
        self.setVisible(False)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 16, 20, 16)

        # Result header with status
        self._header_label = QLabel()
        self._header_label.setWordWrap(True)
        layout.addWidget(self._header_label)

        # Explanation
        self._explanation_label = QLabel()
        self._explanation_label.setTextFormat(Qt.TextFormat.PlainText)
        self._explanation_label.setWordWrap(True)
        self._explanation_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        layout.addWidget(self._explanation_label)

        # Coverage information (above scrollable findings area)
        self._coverage_label = QLabel()
        self._coverage_label.setWordWrap(True)
        self._coverage_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        self._coverage_label.setVisible(False)
        layout.addWidget(self._coverage_label)

        # Scrollable area for findings - dynamically sized
        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll_area.setVisible(False)
        # Set minimum height to show at least one finding fully
        self._scroll_area.setMinimumHeight(180)
        layout.addWidget(self._scroll_area, 1)

        self._findings_widget = QWidget()
        self._findings_layout = QVBoxLayout(self._findings_widget)
        self._findings_layout.setSpacing(8)
        self._findings_layout.setContentsMargins(0, 0, 0, 0)
        self._scroll_area.setWidget(self._findings_widget)

        # Action buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self._edit_button = QPushButton("Edit Requirement")
        self._edit_button.setFixedHeight(32)
        self._edit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._edit_button.setStyleSheet(PRIMARY_BUTTON_STYLE)
        self._edit_button.clicked.connect(self.edit_requested.emit)
        button_layout.addWidget(self._edit_button)

        self._discard_button = QPushButton("Discard")
        self._discard_button.setFixedHeight(32)
        self._discard_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._discard_button.setStyleSheet("""
            QPushButton {
                background-color: #F5F7FB;
                color: #64748B;
                border: 1px solid #E2E8F0;
                border-radius: 4px;
                padding: 6px 16px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #E2E8F0;
                color: #1E293B;
            }
            QPushButton:pressed {
                background-color: #CBD5E1;
            }
        """)
        self._discard_button.clicked.connect(self.discard_requested.emit)
        button_layout.addWidget(self._discard_button)

        self._approve_button = QPushButton("Approve and Save")
        self._approve_button.setFixedHeight(32)
        self._approve_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._approve_button.setStyleSheet(PRIMARY_BUTTON_STYLE)
        self._approve_button.clicked.connect(self.approve_requested.emit)
        button_layout.addWidget(self._approve_button)

        layout.addLayout(button_layout)

    def _clear_findings(self) -> None:
        """Clear all finding widgets."""
        while self._findings_layout.count():
            item = self._findings_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _add_finding_group(
        self,
        title: str,
        findings: list[SemanticFinding],
        color: str,
        expandable: bool = False,
        expanded: bool = True,
    ) -> None:
        """Add a group of findings to the panel."""
        if not findings:
            return

        # Group header with expand/collapse for expandable groups
        if expandable:
            arrow = "▼" if expanded else "▶"
            header = QPushButton(f"{arrow} {title} ({len(findings)})")
            header.setFlat(True)
            header.setCursor(Qt.CursorShape.PointingHandCursor)
            header.setStyleSheet(f"""
                QPushButton {{
                    color: {color};
                    font-size: 13px;
                    font-weight: 600;
                    text-align: left;
                    padding: 4px 0;
                    border: none;
                    background: transparent;
                }}
                QPushButton:hover {{
                    color: {color};
                }}
            """)
            header.clicked.connect(
                lambda checked, h=header, f=findings, c=color: self._toggle_finding_group(h, f, c)
            )
            self._findings_layout.addWidget(header)
            header.setProperty("expanded", expanded)
            header.setProperty("findings", findings)
            header.setProperty("color", color)
        else:
            header = QLabel(f"<b>{title} ({len(findings)})</b>")
            header.setStyleSheet(f"color: {color}; font-size: 13px; margin-top: 8px;")
            self._findings_layout.addWidget(header)

        # Add findings if expanded
        # Create all findings, but hide collapsed groups initially
        for finding in findings:
            finding_widget = self._create_finding_widget(finding, color)
            self._findings_layout.addWidget(finding_widget)
            finding_widget.setProperty("group_header", header)
            finding_widget.setVisible(expanded)

    def _toggle_finding_group(
        self, header: QPushButton, findings: list[SemanticFinding], color: str
    ) -> None:
        """Toggle visibility of findings in an expandable group."""
        expanded = header.property("expanded")
        new_expanded = not expanded
        header.setProperty("expanded", new_expanded)

        # Update arrow
        arrow = "▼" if new_expanded else "▶"
        header.setText(f"{arrow} {header.text()[2:]}")

        # Find and show/hide finding widgets belonging to this group
        for i in range(self._findings_layout.count()):
            item = self._findings_layout.itemAt(i)
            widget = item.widget()
            if widget and widget.property("group_header") == header:
                widget.setVisible(new_expanded)

    def _create_finding_widget(self, finding: SemanticFinding, color: str) -> QWidget:
        """Create a widget for a single finding."""
        widget = QFrame()
        widget.setFrameShape(QFrame.Shape.NoFrame)
        widget.setStyleSheet("""
            QFrame {
                background-color: transparent;
                border: none;
                padding: 0px;
            }
        """)

        layout = QVBoxLayout(widget)
        layout.setSpacing(6)
        layout.setContentsMargins(0, 0, 0, 0)

        # Header row: Requirement ID, Relationship, Similarity
        header_layout = QHBoxLayout()
        header_layout.setSpacing(8)

        req_id_label = QLabel(f"<b>{finding.requirement_id}</b>")
        req_id_label.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px;")
        header_layout.addWidget(req_id_label)

        # Relationship badge - improved readability with white text on colored background
        rel_label = QLabel(finding.relationship.value)
        rel_label.setStyleSheet(f"""
            QLabel {{
                color: white;
                background-color: {color};
                border-radius: 3px;
                padding: 2px 8px;
                font-size: 10px;
                font-weight: 600;
            }}
        """)
        header_layout.addWidget(rel_label)

        # Similarity score with neutral color
        sim_label = QLabel(f"Similarity: {finding.similarity:.3f}")
        sim_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; font-weight: 500;")
        header_layout.addWidget(sim_label)

        header_layout.addStretch()
        layout.addLayout(header_layout)

        # Original text - plain text, no HTML escaping needed
        text_label = QLabel(finding.original_text)
        text_label.setTextFormat(Qt.TextFormat.PlainText)
        text_label.setWordWrap(True)
        text_label.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px;")
        layout.addWidget(text_label)

        # Explanation - plain text, no HTML escaping needed
        exp_label = QLabel(finding.explanation)
        exp_label.setTextFormat(Qt.TextFormat.PlainText)
        exp_label.setWordWrap(True)
        exp_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        layout.addWidget(exp_label)

        # NLI scores - both directional labels and scores
        if finding.nli_scores_e_to_q and finding.nli_scores_q_to_e:
            # Get argmax labels for both directions
            def argmax_label(scores: dict[str, float]) -> str:
                return max(scores, key=scores.get)

            label_e_to_q = argmax_label(finding.nli_scores_e_to_q)
            label_q_to_e = argmax_label(finding.nli_scores_q_to_e)

            # Directional labels summary - clickable to expand
            labels_text = f"E→Q: <b>{label_e_to_q}</b> | Q→E: <b>{label_q_to_e}</b>"
            labels_label = QLabel(labels_text)
            labels_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
            labels_label.setCursor(Qt.CursorShape.PointingHandCursor)
            labels_label.setToolTip("Click to show/hide detailed NLI scores")
            layout.addWidget(labels_label)

            # Expandable detailed scores - word-wrapped
            scores_text = (
                f"E→Q: entailment={finding.nli_scores_e_to_q.get('entailment', 0):.3f}, "
                f"neutral={finding.nli_scores_e_to_q.get('neutral', 0):.3f}, "
                f"contradiction={finding.nli_scores_e_to_q.get('contradiction', 0):.3f} | "
                f"Q→E: entailment={finding.nli_scores_q_to_e.get('entailment', 0):.3f}, "
                f"neutral={finding.nli_scores_q_to_e.get('neutral', 0):.3f}, "
                f"contradiction={finding.nli_scores_q_to_e.get('contradiction', 0):.3f}"
            )
            scores_label = QLabel(scores_text)
            scores_label.setWordWrap(True)
            scores_label.setStyleSheet(
                f"color: {TEXT_MUTED}; font-size: 10px; font-family: monospace;"
            )
            scores_label.setVisible(False)  # Hidden by default
            layout.addWidget(scores_label)

            # Make labels clickable to toggle scores
            labels_label.mousePressEvent = lambda e, sl=scores_label: self._toggle_scores(sl)

        return widget

    def _toggle_scores(self, scores_label: QLabel) -> None:
        """Toggle visibility of detailed NLI scores."""
        scores_label.setVisible(not scores_label.isVisible())

    def show_duplicate_result(self, result: AnalysisResult) -> None:
        """Display a DUPLICATE result (exact match)."""
        self._clear_findings()
        self._header_label.setText(
            '<span style="color: #B45309; font-weight: 600; font-size: 14px;">⚠ DUPLICATE</span>'
        )
        self._explanation_label.setText(
            "The submitted requirement is an exact duplicate of existing requirement(s)."
        )

        # Show exact matches using the new finding widget style
        for match in result.matching_requirements:
            # Create a finding-like object for exact matches
            from framework.consistency import AnalysisResultType, SemanticFinding

            finding = SemanticFinding(
                requirement_id=match.requirement_id,
                original_text=match.original_text,
                relationship=AnalysisResultType.DUPLICATE,
                method="exact_match",
                similarity=1.0,
                explanation="Exact text match after conservative normalization",
                nli_scores_e_to_q=None,
                nli_scores_q_to_e=None,
            )
            finding_widget = self._create_finding_widget(finding, "#B45309")
            self._findings_layout.addWidget(finding_widget)

        # Show coverage info above scrollable area
        if result.coverage:
            repo_size = result.coverage.get("repository_size", 0)
            evaluated = result.coverage.get("evaluated", 0)
            skipped = result.coverage.get("skipped", 0)
            coverage_text = (
                f"Analysis scope: {result.analysis_scope} | "
                f"Repository: {repo_size} | "
                f"Evaluated: {evaluated} | "
                f"Skipped: {skipped}"
            )
            self._coverage_label.setText(coverage_text)
            self._coverage_label.setVisible(True)
        else:
            self._coverage_label.setVisible(False)

        self._scroll_area.setVisible(True)

        self._edit_button.setVisible(True)
        self._discard_button.setVisible(True)
        self._approve_button.setVisible(False)
        self.setVisible(True)

    def show_semantic_result(self, result: AnalysisResult) -> None:
        """Display semantic analysis results with grouped findings."""
        self._clear_findings()

        if result.admission_recommendation.value == "REVIEW_REQUIRED":
            self._header_label.setText(
                '<span style="color: #B45309; font-weight: 600; font-size: 14px;">'
                "⚠ Requirement Needs Review</span>"
            )
        else:
            self._header_label.setText(
                '<span style="color: #059669; font-weight: 600; font-size: 14px;">'
                "✓ No Blocking Findings</span>"
            )

        self._explanation_label.setText(result.explanation)

        # Show coverage information above the scrollable findings area
        if result.coverage:
            repo_size = result.coverage.get("repository_size", 0)
            evaluated = result.coverage.get("evaluated", 0)
            skipped = result.coverage.get("skipped", 0)

            if repo_size == 0:
                coverage_text = (
                    f"Analysis scope: {result.analysis_scope} | "
                    f"Repository: {repo_size} (empty) | "
                    f"Evaluated: {evaluated} | "
                    f"Skipped: {skipped}"
                )
            elif evaluated == 0:
                coverage_text = (
                    f"Analysis scope: {result.analysis_scope} | "
                    f"Repository: {repo_size} | "
                    f"Evaluated: {evaluated} (no candidates above threshold) | "
                    f"Skipped: {skipped}"
                )
            else:
                coverage_text = (
                    f"Analysis scope: {result.analysis_scope} | "
                    f"Repository: {repo_size} | "
                    f"Evaluated: {evaluated} | "
                    f"Skipped: {skipped}"
                )
            self._coverage_label.setText(coverage_text)
            self._coverage_label.setVisible(True)
        else:
            self._coverage_label.setVisible(False)

        # Show only non-empty blocking finding groups
        has_blocking_findings = False

        if result.conflict_findings:
            self._add_finding_group(
                "Potential Conflicts",
                list(result.conflict_findings),
                "#DC2626",  # Red
            )
            has_blocking_findings = True

        if result.duplicate_findings:
            self._add_finding_group(
                "Potential Duplicates",
                list(result.duplicate_findings),
                "#B45309",  # Amber
            )
            has_blocking_findings = True

        if result.uncertain_findings:
            self._add_finding_group(
                "Uncertain Relationships",
                list(result.uncertain_findings),
                "#64748B",  # Gray
            )
            has_blocking_findings = True

        # Hide compatible findings by default under an expandable section
        if result.compatible_findings:
            self._add_finding_group(
                "Compatible",
                list(result.compatible_findings),
                "#059669",  # Green
                expandable=True,
                expanded=False,  # Collapsed by default
            )

        # Show scroll area if there are any findings (blocking or compatible)
        has_any_findings = has_blocking_findings or bool(result.compatible_findings)
        self._scroll_area.setVisible(has_any_findings)

        # Show buttons based on admission recommendation
        if result.admission_recommendation.value == "REVIEW_REQUIRED":
            self._edit_button.setVisible(True)
            self._discard_button.setVisible(True)
            self._approve_button.setVisible(False)
        else:
            self._edit_button.setVisible(False)
            self._discard_button.setVisible(False)
            self._approve_button.setVisible(True)

        self.setVisible(True)

    def show_no_exact_duplicate_result(self, result: AnalysisResult) -> None:
        """Display a NO_EXACT_DUPLICATE result (success - legacy M2.3)."""
        self._clear_findings()
        self._coverage_label.hide()
        self._header_label.setText(
            '<span style="color: #059669; font-weight: 600; font-size: 14px;">'
            "✓ Requirement Added</span>"
        )
        self._explanation_label.setText(result.explanation)
        self._scroll_area.setVisible(False)
        self._edit_button.setVisible(False)
        self._discard_button.setVisible(False)
        self._approve_button.setVisible(False)
        self.setVisible(True)

    def show_error(self, message: str) -> None:
        """Display an analysis error."""
        self._clear_findings()
        self._coverage_label.hide()
        self._header_label.setText(
            '<span style="color: #DC2626; font-weight: 600; font-size: 14px;">'
            "✗ Analysis Failed</span>"
        )
        # Use plain text for error messages to avoid HTML injection
        self._explanation_label.setText(message)
        self._scroll_area.setVisible(False)
        self._edit_button.setVisible(False)
        self._discard_button.setVisible(False)
        self._approve_button.setVisible(False)
        self.setVisible(True)

    def show_warning(self, message: str) -> None:
        """Display a warning (e.g., successful save but failed refresh)."""
        self._clear_findings()
        self._coverage_label.hide()
        self._header_label.setText(
            '<span style="color: #B45309; font-weight: 600; font-size: 14px;">⚠ Warning</span>'
        )
        # Use plain text for warning messages to avoid HTML injection
        self._explanation_label.setText(message)
        self._scroll_area.setVisible(False)
        self._edit_button.setVisible(False)
        self._discard_button.setVisible(False)
        self._approve_button.setVisible(False)
        self.setVisible(True)

    def hide(self) -> None:
        """Hide the result panel."""
        super().setVisible(False)


class _CircularSpinner(QLabel):
    """Custom circular spinner widget using QPainter."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(24, 24)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._rotate)
        self._timer.setInterval(50)  # 20 FPS

    def _rotate(self) -> None:
        self._angle = (self._angle + 30) % 360
        self.update()

    def start(self) -> None:
        self._timer.start()
        self.setVisible(True)

    def stop(self) -> None:
        self._timer.stop()
        self.setVisible(False)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Draw background circle
        pen_bg = QPen(QColor("#E2E8F0"), 3)
        pen_bg.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen_bg)
        painter.drawArc(3, 3, 18, 18, 0, 360 * 16)

        # Draw animated arc
        pen_fg = QPen(QColor("#285B99"), 3)
        pen_fg.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen_fg)
        # Start at -90 degrees (top), span based on angle
        start_angle = (90 - self._angle) * 16
        span_angle = 90 * 16  # 90 degree arc
        painter.drawArc(3, 3, 18, 18, start_angle, span_angle)


class LoadingIndicator(QFrame):
    """Genuine animated circular indeterminate loading indicator with text."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("loadingIndicator")
        self.setVisible(False)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(0, 8, 0, 8)

        # Custom circular spinner
        self._spinner = _CircularSpinner()
        layout.addWidget(self._spinner)

        # Loading text
        self._label = QLabel("Analyzing requirement...")
        self._label.setStyleSheet("color: #64748B; font-size: 13px;")
        layout.addWidget(self._label)

        layout.addStretch()

    def start_animation(self) -> None:
        """Start the spinner animation."""
        self.setVisible(True)
        self._spinner.start()

    def stop_animation(self) -> None:
        """Stop the spinner animation."""
        self._spinner.stop()
        self.setVisible(False)
