"""Requirements page widget for the Requirements Manager GUI."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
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

from framework.requirements_manager import RequirementManager


class RequirementsPage(QWidget):
    """Requirements management page with input, list, and feedback."""

    requirement_added = Signal(str)

    def __init__(self, manager: RequirementManager) -> None:
        super().__init__()
        self._manager = manager
        self._setup_ui()
        self._connect_signals()
        self._refresh_requirements_list()

    def _setup_ui(self) -> None:
        """Set up the requirements page UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(16)
        layout.setContentsMargins(0, 0, 0, 0)

        # Input panel
        input_panel = QFrame()
        input_panel.setObjectName("inputPanel")
        input_panel.setStyleSheet("""
            QFrame#inputPanel {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
            }
        """)
        input_layout = QVBoxLayout(input_panel)
        input_layout.setSpacing(12)
        input_layout.setContentsMargins(20, 16, 20, 16)

        # Label above input
        input_label = QLabel("New Requirement")
        input_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #1E293B;")
        input_layout.addWidget(input_label)

        # Text input
        self._requirement_input = QTextEdit()
        self._requirement_input.setPlaceholderText(
            "Enter a natural-language requirement...\n"
            "Example: The system shall validate user input before processing."
        )
        self._requirement_input.setFixedHeight(72)
        self._requirement_input.setStyleSheet("""
            QTextEdit {
                border: 1px solid #E2E8F0;
                border-radius: 6px;
                padding: 10px 12px;
                font-size: 13px;
                background-color: #FAFAFA;
                color: #1E293B;
            }
            QTextEdit:focus {
                border: 2px solid #285B99;
                background-color: #FFFFFF;
            }
        """)
        input_layout.addWidget(self._requirement_input)

        # Add button - right aligned
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        self._add_button = QPushButton("Add Requirement")
        self._add_button.setFixedHeight(36)
        self._add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_button.setStyleSheet("""
            QPushButton {
                background-color: #285B99;
                color: #FFFFFF;
                border: none;
                border-radius: 6px;
                font-size: 13px;
                font-weight: 600;
                padding: 0 20px;
            }
            QPushButton:hover {
                background-color: #1E4A7A;
            }
            QPushButton:pressed {
                background-color: #163A5E;
            }
            QPushButton:disabled {
                background-color: #CBD5E1;
                color: #94A3B8;
            }
        """)
        button_layout.addWidget(self._add_button)
        input_layout.addLayout(button_layout)

        layout.addWidget(input_panel)

        # Requirements list panel
        list_panel = QFrame()
        list_panel.setObjectName("listPanel")
        list_panel.setStyleSheet("""
            QFrame#listPanel {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
            }
        """)
        list_layout = QVBoxLayout(list_panel)
        list_layout.setSpacing(12)
        list_layout.setContentsMargins(20, 16, 20, 16)

        # List header with count on right
        list_header = QHBoxLayout()
        list_header.setSpacing(12)

        list_label = QLabel("Requirements")
        list_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #1E293B;")
        list_header.addWidget(list_label)

        list_header.addStretch()

        self._count_label = QLabel("0 requirements")
        self._count_label.setStyleSheet("font-size: 13px; color: #64748B;")
        list_header.addWidget(self._count_label)

        list_layout.addLayout(list_header)

        # Requirements list
        self._requirements_list = QListWidget()
        self._requirements_list.setStyleSheet("""
            QListWidget {
                border: 1px solid #E2E8F0;
                border-radius: 6px;
                background-color: #FAFAFA;
                font-size: 13px;
                color: #1E293B;
                outline: none;
            }
            QListWidget::item {
                padding: 12px 16px;
                border-bottom: 1px solid #F1F5F9;
            }
            QListWidget::item:selected {
                background-color: #EFF6FF;
                color: #1E293B;
                border-left: 3px solid #285B99;
            }
            QListWidget::item:hover {
                background-color: #F8FAFC;
            }
            QListWidget::item:last {
                border-bottom: none;
            }
        """)
        self._requirements_list.setAlternatingRowColors(False)
        self._requirements_list.setWordWrap(True)
        self._requirements_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        list_layout.addWidget(self._requirements_list, 1)

        layout.addWidget(list_panel, 1)

        # Status bar
        self._status_label = QLabel("Ready")
        self._status_label.setStyleSheet("color: #64748B; font-size: 12px; padding: 8px 0;")
        layout.addWidget(self._status_label)

    def _connect_signals(self) -> None:
        """Connect UI signals to handlers."""
        self._add_button.clicked.connect(self._on_add_requirement)
        self._requirement_input.textChanged.connect(self._on_text_changed)

    def _on_text_changed(self) -> None:
        """Update status when text changes."""
        text = self._requirement_input.toPlainText().strip()
        if text:
            self._status_label.setText(f"Ready to add requirement ({len(text)} characters)")
        else:
            self._status_label.setText("Ready")

    def _on_add_requirement(self) -> None:
        """Handle Add Requirement button click."""
        text = self._requirement_input.toPlainText().strip()

        if not text:
            QMessageBox.warning(
                self,
                "Invalid Input",
                "Please enter a requirement before adding.",
                QMessageBox.StandardButton.Ok,
            )
            return

        try:
            requirement = self._manager.add_requirement(text)
            self._requirement_input.clear()
            self._refresh_requirements_list()
            self._status_label.setText(f"Added requirement {requirement.id}")
            self.requirement_added.emit(requirement.id)
        except ValueError as e:
            QMessageBox.warning(
                self,
                "Invalid Input",
                str(e),
                QMessageBox.StandardButton.Ok,
            )

    def _refresh_requirements_list(self) -> None:
        """Refresh the requirements list display."""
        self._requirements_list.clear()

        for req in self._manager.get_requirements():
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.DisplayRole, f"{req.id}  —  {req.text}")
            item.setToolTip(f"ID: {req.id}\nText: {req.text}")
            self._requirements_list.addItem(item)

        count = len(self._manager)
        self._count_label.setText(f"{count} requirement{'s' if count != 1 else ''}")
        if count == 0:
            self._status_label.setText("No requirements yet")
        else:
            self._status_label.setText(f"{count} requirement{'s' if count != 1 else ''} in list")
