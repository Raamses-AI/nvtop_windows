"""llmwatch: a cross-platform GPU/VRAM monitor aimed at LLM inference.

Same behaviour in a Linux terminal and a Windows PowerShell console: the only
hard dependency is the ``nvidia-smi`` that ships with the driver, and the UI is
hand-rolled ANSI (no curses) so a terminal resize never wedges the process.
"""

from __future__ import annotations

from .cli import main
from .version import __version__

__all__ = ["main", "__version__"]
