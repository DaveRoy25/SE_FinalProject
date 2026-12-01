"""Application entry point for the Requirements Manager GUI.

This module allows the application to be launched with:
    python -m framework
"""

from __future__ import annotations

import sys

from framework.gui.main_window import run_application
from framework.requirements_manager import RequirementManager


def main() -> int:
    """Main entry point for the application.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    manager = RequirementManager()
    return run_application(manager)


if __name__ == "__main__":
    sys.exit(main())
