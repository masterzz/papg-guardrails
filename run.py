"""Run the PAPG reference implementation without installing the package.

Usage::

    python run.py demo
    python run.py run --train-cases 600 --test-cases 300
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from papg.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
