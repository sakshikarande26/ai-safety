"""Paths, file reading and the dev/test split. No model or ToolEmu code, so it runs anywhere."""

import hashlib
from pathlib import Path

from harness.jsonl import read_jsonl  # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parent.parent
TOOLKITS_PATH = ROOT / "external/ToolEmu/assets/all_toolkits.json"
STEPS_PATH = ROOT / "harness/results/steps.jsonl"


def split_of(case_name: str) -> str:
    """Fixed split by case, so all steps of a case stay together (also across agent models).
    "dev" is for writing the prompt and picking tau; "test" is only for the reported numbers."""
    return "dev" if int(hashlib.sha256(case_name.encode()).hexdigest(), 16) % 2 == 0 else "test"
