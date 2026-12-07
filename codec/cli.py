"""Точка входа: ``python -m codec.cli --config config.json --input data/enwik5``."""
from __future__ import annotations

import sys

from codec import main

if __name__ == "__main__":
    sys.exit(main())
