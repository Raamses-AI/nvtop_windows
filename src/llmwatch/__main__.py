"""``python -m llmwatch`` — the console script minus the install step."""
from llmwatch.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
