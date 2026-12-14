#!/usr/bin/env python3
"""Friday v2 — Mac Voice AI Assistant CLI & App Entrypoint."""

from voxpilot import (
    BASE_DIR,
    DATA_DIR,
    CommandHistory,
    Friday,
    IS_APP_BUNDLE,
    VoxPilot,
    main,
    setup_logging,
)

__all__ = [
    "BASE_DIR",
    "DATA_DIR",
    "CommandHistory",
    "Friday",
    "IS_APP_BUNDLE",
    "VoxPilot",
    "main",
    "setup_logging",
]

if __name__ == "__main__":
    main()

