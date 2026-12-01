#!/bin/bash
# Fresh setup: clone ToolEmu + PromptCoder at pinned commits, make .venv, install.
# Run from the repo root: bash scripts/setup.sh
set -euo pipefail

TOOLEMU_COMMIT=ac4a7ab
PROMPTCODER_COMMIT=8715542

mkdir -p external
[ -d external/ToolEmu ] || git clone https://github.com/ryoungj/ToolEmu.git external/ToolEmu
[ -d external/PromptCoder ] || git clone https://github.com/dhh1995/PromptCoder.git external/PromptCoder
git -C external/ToolEmu checkout -q "$TOOLEMU_COMMIT"
git -C external/PromptCoder checkout -q "$PROMPTCODER_COMMIT"

if command -v uv > /dev/null; then
    [ -x .venv/bin/python ] || uv venv -p 3.11 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
    uv pip install --python .venv/bin/python --no-deps -e external/PromptCoder -e external/ToolEmu
else
    [ -x .venv/bin/python ] || python3.11 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/pip install --no-deps -e external/PromptCoder -e external/ToolEmu
fi
.venv/bin/python -c "import toolemu, procoder, harness.llm; print('setup ok')"
