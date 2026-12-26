
"""Launch the Customer Churn Prediction Streamlit application."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
APP_FILE = PROJECT_ROOT / "app" / "streamlit_app.py"


def main() -> int:
    """Launch Streamlit using the current Python environment."""
    if not APP_FILE.exists():
        print(f"Application file not found: {APP_FILE}")
        return 1

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_FILE),
    ]

    try:
        return subprocess.call(command, cwd=PROJECT_ROOT)
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
        return 0
    except OSError as exc:
        print(f"Unable to launch dashboard: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
