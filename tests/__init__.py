"""Test package: puts src/ on sys.path so llmwatch imports either way.

Run from the repo root with any of:
    python3 -m unittest discover -s tests -t .
    python3 run_tests.py
"""

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REPO_ROOT = SRC.parent
