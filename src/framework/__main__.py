"""Application entry point for the Requirements Manager GUI.

This module allows the application to be launched with:
    python -m framework
"""

from __future__ import annotations

import sys

from framework.gui.main_window import run_application


def main() -> int:
    """Main entry point for the application.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    return run_application()


if __name__ == "__main__":
    sys.exit(main())
