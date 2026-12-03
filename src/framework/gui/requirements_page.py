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

from framework.gui.styles import (
    CONTENT_PANEL_STYLE,
    LIST_WIDGET_STYLE,
    PRIMARY_BUTTON_STYLE,
    REQUIREMENTS_COUNT_LABEL_STYLE,
    REQUIREMENTS_INPUT_LABEL_STYLE,
    REQUIREMENTS_STATUS_LABEL_STYLE,
    TEXT_EDIT_STYLE,
)
from framework.requirements_manager import RequirementManager
from framework.storage import DatabaseError, ProjectStorageError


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
        self._add_button = QPushButton("Add Requirement")
        self._add_button.setFixedHeight(36)
        self._add_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_button.setStyleSheet(PRIMARY_BUTTON_STYLE)
        button_layout.addWidget(self._add_button)
        input_layout.addLayout(button_layout)

        layout.addWidget(input_panel)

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

        # Step 1: Save the requirement
        requirement = None
        try:
            requirement = self._manager.add_requirement(text)
        except ValueError as e:
            # Validation error - keep input, show error
            QMessageBox.warning(
                self,
                "Invalid Input",
                str(e),
                QMessageBox.StandardButton.Ok,
            )
            return
        except (DatabaseError, ProjectStorageError) as e:
            # Storage error - preserve input, show meaningful error
            QMessageBox.critical(
                self,
                "Failed to Save Requirement",
                f"Could not save requirement to database:\n{e}\n\n"
                "Your input has been preserved. Please try again.",
                QMessageBox.StandardButton.Ok,
            )
            return

        # Step 2: Clear input only after successful save
        self._requirement_input.clear()

        # Step 3: Refresh the display
        try:
            self._refresh_requirements_list()
        except Exception as e:
            # Refresh failed but requirement was saved
            QMessageBox.warning(
                self,
                "Display Refresh Failed",
                f"Requirement {requirement.id} was saved successfully, "
                f"but the display could not be refreshed:\n{e}\n\n"
                "The requirement will appear after restarting the application.",
                QMessageBox.StandardButton.Ok,
            )
            self._status_label.setText(f"Saved {requirement.id} (display refresh failed)")
            return

        # Success
        self._status_label.setText(f"Added requirement {requirement.id}")
        self.requirement_added.emit(requirement.id)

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
