"""Analysis result widgets for the Requirements Manager GUI."""

from __future__ import annotations

import html

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from framework.consistency import AnalysisResult
from framework.gui.styles import CONTENT_PANEL_STYLE, PRIMARY_BUTTON_STYLE


class ResultPanel(QFrame):
    """Panel for displaying analysis results with actions."""

    edit_requested = Signal()
    discard_requested = Signal()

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
        self._explanation_label.setWordWrap(True)
        self._explanation_label.setStyleSheet("color: #64748B;")
        layout.addWidget(self._explanation_label)

        # Matching requirements list
        self._matches_label = QLabel()
        self._matches_label.setWordWrap(True)
        self._matches_label.setStyleSheet("color: #1E293B;")
        self._matches_label.setVisible(False)
        layout.addWidget(self._matches_label)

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

        layout.addLayout(button_layout)

    def show_duplicate_result(self, result: AnalysisResult) -> None:
        """Display a DUPLICATE result."""
        self._header_label.setText(
            '<span style="color: #B45309; font-weight: 600; font-size: 14px;">⚠ DUPLICATE</span>'
        )
        self._explanation_label.setText("The submitted requirement already exists in this project.")

        # Show matching requirements with HTML escaping
        match_lines = []
        for match in result.matching_requirements:
            escaped_text = html.escape(match.original_text)
            match_lines.append(f"<b>{match.requirement_id}</b>: {escaped_text}")
        self._matches_label.setText("<br>".join(match_lines))
        self._matches_label.setVisible(True)

        self._edit_button.setVisible(True)
        self._discard_button.setVisible(True)
        self.setVisible(True)

    def show_no_exact_duplicate_result(self, result: AnalysisResult) -> None:
        """Display a NO_EXACT_DUPLICATE result (success)."""
        self._header_label.setText(
            '<span style="color: #059669; font-weight: 600; font-size: 14px;">'
            "✓ Requirement Added</span>"
        )
        self._explanation_label.setText(result.explanation)
        self._matches_label.setVisible(False)
        self._edit_button.setVisible(False)
        self._discard_button.setVisible(False)
        self.setVisible(True)

    def show_error(self, message: str) -> None:
        """Display an analysis error."""
        self._header_label.setText(
            '<span style="color: #DC2626; font-weight: 600; font-size: 14px;">'
            "✗ Analysis Failed</span>"
        )
        # Use plain text for error messages to avoid HTML injection
        self._explanation_label.setText(html.escape(message))
        self._matches_label.setVisible(False)
        self._edit_button.setVisible(False)
        self._discard_button.setVisible(False)
        self.setVisible(True)

    def show_warning(self, message: str) -> None:
        """Display a warning (e.g., successful save but failed refresh)."""
        self._header_label.setText(
            '<span style="color: #B45309; font-weight: 600; font-size: 14px;">⚠ Warning</span>'
        )
        # Use plain text for warning messages to avoid HTML injection
        self._explanation_label.setText(html.escape(message))
        self._matches_label.setVisible(False)
        self._edit_button.setVisible(False)
        self._discard_button.setVisible(False)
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
