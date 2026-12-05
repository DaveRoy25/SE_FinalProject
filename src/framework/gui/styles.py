"""Centralized GUI styling for the Requirements Manager application.

This module provides shared style constants to eliminate
duplicated stylesheet strings across GUI modules.
"""

# Color palette
SIDEBAR_BACKGROUND = "#192840"
SIDEBAR_ACCENT = "#2B5388"
SIDEBAR_ACCENT_HOVER = "#1E3A5F"
SIDEBAR_TEXT_PRIMARY = "#FFFFFF"
SIDEBAR_TEXT_SECONDARY = "#E2E8F0"
SIDEBAR_TEXT_MUTED = "#94A3B8"
SIDEBAR_TEXT_ERROR = "#FCA5A5"
SIDEBAR_ERROR_BORDER = "#EF4444"

CONTENT_BACKGROUND = "#F5F7FB"
PANEL_BACKGROUND = "#FFFFFF"
PANEL_BORDER = "#E2E8F0"
PANEL_BORDER_FOCUS = "#285B99"
PANEL_HOVER = "#F8FAFC"
PANEL_SELECTED = "#EFF6FF"
PANEL_SELECTED_BORDER = "#285B99"

TEXT_PRIMARY = "#1E293B"
TEXT_SECONDARY = "#64748B"
TEXT_MUTED = "#94A3B8"
TEXT_ERROR = "#DC2626"
TEXT_ERROR_BG = "#FEF2F2"
TEXT_ERROR_BORDER = "#FECACA"

BUTTON_PRIMARY_BG = "#285B99"
BUTTON_PRIMARY_HOVER = "#1E4A7A"
BUTTON_PRIMARY_PRESSED = "#163A5E"
BUTTON_PRIMARY_DISABLED_BG = "#CBD5E1"
BUTTON_PRIMARY_DISABLED_TEXT = "#94A3B8"

BUTTON_SECONDARY_BG = "#FFFFFF"
BUTTON_SECONDARY_TEXT = "#285B99"
BUTTON_SECONDARY_BORDER = "#285B99"
BUTTON_SECONDARY_HOVER = "#EFF6FF"
BUTTON_SECONDARY_PRESSED = "#DBEAFE"

BUTTON_DANGER_BG = "transparent"
BUTTON_DANGER_TEXT = "#FCA5A5"
BUTTON_DANGER_BORDER = "#EF4444"
BUTTON_DANGER_HOVER = "#EF4444"
BUTTON_DANGER_HOVER_TEXT = "#FFFFFF"
BUTTON_DANGER_PRESSED = "#DC2626"

INPUT_BG = "#FAFAFA"
INPUT_BG_FOCUS = "#FFFFFF"
INPUT_BORDER = "#E2E8F0"
INPUT_BORDER_FOCUS = "#285B99"
INPUT_TEXT = "#1E293B"
INPUT_PLACEHOLDER = "#64748B"
INPUT_READONLY_BG = "#FAFAFA"
INPUT_READONLY_TEXT = "#64748B"

LIST_BG = "#FAFAFA"
LIST_BORDER = "#E2E8F0"
LIST_ITEM_PADDING = "12px 16px"
LIST_ITEM_BORDER = "#F1F5F9"
LIST_SELECTED_BG = "#EFF6FF"
LIST_SELECTED_BORDER = "#285B99"
LIST_HOVER_BG = "#F8FAFC"

# Sidebar styles
SIDEBAR_TITLE_STYLE = f"""
    QLabel {{
        color: {SIDEBAR_TEXT_PRIMARY};
        font-size: 16px;
        font-weight: 600;
        padding: 8px 12px;
    }}
"""

SIDEBAR_PROJECT_NAME_STYLE = f"""
    QLabel {{
        color: {SIDEBAR_TEXT_PRIMARY};
        font-size: 13px;
        font-weight: 600;
        padding: 4px 12px;
    }}
"""

SIDEBAR_SOURCE_DIR_STYLE = f"""
    QLabel {{
        color: {SIDEBAR_TEXT_MUTED};
        font-size: 11px;
        padding: 0 12px 8px 12px;
    }}
"""

SIDEBAR_SEPARATOR_STYLE = f"""
    QFrame {{
        color: {SIDEBAR_ACCENT};
        background-color: {SIDEBAR_ACCENT};
        max-height: 1px;
    }}
"""

SIDEBAR_VERSION_STYLE = f"""
    QLabel {{
        color: {SIDEBAR_TEXT_MUTED};
        font-size: 11px;
        padding: 8px 12px;
    }}
"""

SIDEBAR_BUTTON_STYLE = f"""
    QPushButton {{
        color: {SIDEBAR_TEXT_SECONDARY};
        background-color: transparent;
        border: none;
        border-radius: 6px;
        padding: 12px 16px;
        font-size: 14px;
        font-weight: 500;
        text-align: left;
    }}
    QPushButton:hover {{
        background-color: {SIDEBAR_ACCENT};
        color: {SIDEBAR_TEXT_PRIMARY};
    }}
    QPushButton:checked {{
        background-color: {SIDEBAR_ACCENT};
        color: {SIDEBAR_TEXT_PRIMARY};
        font-weight: 600;
    }}
    QPushButton:pressed {{
        background-color: {SIDEBAR_ACCENT_HOVER};
    }}
    QPushButton:disabled {{
        color: {SIDEBAR_TEXT_MUTED};
    }}
"""

SIDEBAR_ACTION_BUTTON_STYLE = f"""
    QPushButton {{
        color: {SIDEBAR_TEXT_SECONDARY};
        background-color: transparent;
        border: 1px solid {SIDEBAR_ACCENT};
        border-radius: 6px;
        padding: 12px 16px;
        font-size: 14px;
        font-weight: 500;
        text-align: left;
    }}
    QPushButton:hover {{
        background-color: {SIDEBAR_ACCENT};
        color: {SIDEBAR_TEXT_PRIMARY};
    }}
    QPushButton:pressed {{
        background-color: {SIDEBAR_ACCENT_HOVER};
    }}
"""

SIDEBAR_CLOSE_BUTTON_STYLE = f"""
    QPushButton {{
        color: {SIDEBAR_TEXT_ERROR};
        background-color: transparent;
        border: 1px solid {SIDEBAR_ERROR_BORDER};
        border-radius: 6px;
        padding: 10px 16px;
        font-size: 13px;
        font-weight: 500;
        text-align: left;
    }}
    QPushButton:hover {{
        background-color: {SIDEBAR_ERROR_BORDER};
        color: {SIDEBAR_TEXT_PRIMARY};
    }}
    QPushButton:pressed {{
        background-color: {BUTTON_DANGER_PRESSED};
    }}
"""

# Primary action button (Create, Add Requirement, etc.)
PRIMARY_BUTTON_STYLE = f"""
    QPushButton {{
        background-color: {BUTTON_PRIMARY_BG};
        color: {SIDEBAR_TEXT_PRIMARY};
        border: none;
        border-radius: 6px;
        font-size: 13px;
        font-weight: 600;
        padding: 0 20px;
    }}
    QPushButton:hover {{
        background-color: {BUTTON_PRIMARY_HOVER};
    }}
    QPushButton:pressed {{
        background-color: {BUTTON_PRIMARY_PRESSED};
    }}
    QPushButton:disabled {{
        background-color: {BUTTON_PRIMARY_DISABLED_BG};
        color: {BUTTON_PRIMARY_DISABLED_TEXT};
    }}
"""

# Secondary action button (Browse, Cancel, etc.)
SECONDARY_BUTTON_STYLE = f"""
    QPushButton {{
        background-color: {BUTTON_SECONDARY_BG};
        color: {BUTTON_SECONDARY_TEXT};
        border: 1px solid {BUTTON_SECONDARY_BORDER};
        border-radius: 6px;
        font-size: 13px;
        font-weight: 500;
        padding: 0 16px;
    }}
    QPushButton:hover {{
        background-color: {BUTTON_SECONDARY_HOVER};
    }}
    QPushButton:pressed {{
        background-color: {BUTTON_SECONDARY_PRESSED};
    }}
"""

# Danger/remove button
DANGER_BUTTON_STYLE = f"""
    QPushButton {{
        background-color: transparent;
        color: {TEXT_SECONDARY};
        border: 1px solid {PANEL_BORDER};
        border-radius: 6px;
        font-size: 13px;
        padding: 0 20px;
    }}
    QPushButton:hover {{
        background-color: {TEXT_ERROR_BG};
        color: {TEXT_ERROR};
        border-color: {TEXT_ERROR_BORDER};
    }}
    QPushButton:pressed {{
        background-color: #FEE2E2;
    }}
    QPushButton:disabled {{
        color: {TEXT_MUTED};
        border-color: {PANEL_BORDER};
    }}
"""

# Text input styles
TEXT_INPUT_STYLE = f"""
    QLineEdit {{
        border: 1px solid {INPUT_BORDER};
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 13px;
        background-color: {INPUT_BG};
        color: {INPUT_TEXT};
        min-width: 300px;
    }}
    QLineEdit:focus {{
        border: 2px solid {INPUT_BORDER_FOCUS};
        background-color: {INPUT_BG_FOCUS};
    }}
"""

TEXT_INPUT_READONLY_STYLE = f"""
    QLineEdit {{
        border: 1px solid {INPUT_BORDER};
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 13px;
        background-color: {INPUT_READONLY_BG};
        color: {INPUT_READONLY_TEXT};
    }}
"""

TEXT_INPUT_FOCUSED_STYLE = f"""
    QLineEdit {{
        border: 1px solid {INPUT_BORDER};
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 13px;
        background-color: {INPUT_BG_FOCUS};
        color: {INPUT_TEXT};
    }}
    QLineEdit:focus {{
        border: 2px solid {INPUT_BORDER_FOCUS};
    }}
"""

# Text edit styles (multiline)
TEXT_EDIT_STYLE = f"""
    QTextEdit {{
        border: 1px solid {INPUT_BORDER};
        border-radius: 6px;
        padding: 10px 12px;
        font-size: 13px;
        background-color: {INPUT_BG};
        color: {INPUT_TEXT};
    }}
    QTextEdit:focus {{
        border: 2px solid {INPUT_BORDER_FOCUS};
        background-color: {INPUT_BG_FOCUS};
    }}
"""

# Panel styles
CONTENT_PANEL_STYLE = f"""
    QFrame#inputPanel, QFrame#listPanel, QFrame#resultPanel, QFrame#loadingIndicator {{
        background-color: {PANEL_BACKGROUND};
        border: 1px solid {PANEL_BORDER};
        border-radius: 8px;
    }}
"""

# List widget styles
LIST_WIDGET_STYLE = f"""
    QListWidget {{
        border: 1px solid {LIST_BORDER};
        border-radius: 6px;
        background-color: {LIST_BG};
        font-size: 13px;
        color: {TEXT_PRIMARY};
        outline: none;
    }}
    QListWidget::item {{
        padding: {LIST_ITEM_PADDING};
        border-bottom: 1px solid {LIST_ITEM_BORDER};
    }}
    QListWidget::item:selected {{
        background-color: {LIST_SELECTED_BG};
        color: {TEXT_PRIMARY};
        border-left: 3px solid {LIST_SELECTED_BORDER};
    }}
    QListWidget::item:hover {{
        background-color: {LIST_HOVER_BG};
    }}
    QListWidget::item:last {{
        border-bottom: none;
    }}
"""

# Welcome screen specific styles
WELCOME_HEADING_STYLE = f"""
    QLabel {{
        color: {TEXT_PRIMARY};
        font-size: 28px;
        font-weight: 700;
    }}
"""

WELCOME_SUBTITLE_STYLE = f"""
    QLabel {{
        color: {TEXT_SECONDARY};
        font-size: 14px;
    }}
"""

WELCOME_SECTION_LABEL_STYLE = f"""
    QLabel {{
        font-size: 16px;
        font-weight: 600;
        color: {TEXT_PRIMARY};
    }}
"""

WELCOME_EMPTY_STATE_STYLE = f"""
    QLabel {{
        color: {TEXT_MUTED};
        font-size: 13px;
        padding: 24px;
    }}
"""

# Requirements page specific styles
REQUIREMENTS_INPUT_LABEL_STYLE = f"""
    QLabel {{
        font-size: 14px;
        font-weight: 600;
        color: {TEXT_PRIMARY};
    }}
"""

REQUIREMENTS_COUNT_LABEL_STYLE = f"""
    QLabel {{
        font-size: 13px;
        color: {TEXT_SECONDARY};
    }}
"""

REQUIREMENTS_STATUS_LABEL_STYLE = f"""
    QLabel {{
        color: {TEXT_SECONDARY};
        font-size: 12px;
        padding: 8px 0;
    }}
"""

# Dialog styles
DIALOG_RESULT_PATH_STYLE = f"""
    QLabel {{
        color: {TEXT_SECONDARY};
        font-size: 12px;
        padding-left: 4px;
    }}
"""
