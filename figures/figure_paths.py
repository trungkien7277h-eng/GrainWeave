"""Paths for optional aggregate tables and graphics, independent of training."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("GRAINWEAVE_SOURCE", ROOT / "source-data"))
OUTPUT = Path(os.environ.get("GRAINWEAVE_OUTPUT", ROOT / "redrawn"))

if not SOURCE.is_dir():
    raise FileNotFoundError(
        "Optional aggregate inputs are absent. Read figures/README.md. For the self-contained example, use python scripts/example.py."
    )
