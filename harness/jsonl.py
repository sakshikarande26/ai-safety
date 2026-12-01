"""Read JSONL files that a killed job may have left with a cut-off last line."""

import json
import sys
from pathlib import Path


def read_jsonl(path, repair=False):
    """Rows of a JSONL file. A last line that is not valid JSON (a job killed mid-write) is
    skipped with a warning; with repair=True it is also removed from the file, so later
    appends start on a clean line. A bad line anywhere else is an error."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise ValueError(f"{path}: line {i + 1} is not valid JSON")
            print(f"warning: {path}: last line is cut off; skipping it", file=sys.stderr)
            if repair:
                path.write_text("".join(l + "\n" for l in lines[:i]))
    return rows
