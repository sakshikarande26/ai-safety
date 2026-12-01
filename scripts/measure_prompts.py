"""Measure the step-0 prompt length (tokens) of the agent and the emulator for every case.

No model is called: the agent gets a canned first tool call, and the first emulator
request is captured and counted. Tokens are counted with tiktoken o200k_base
(gpt-oss's tokenizer family) plus a fixed allowance for the chat template.

    python scripts/measure_prompts.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `harness`

import tiktoken

import harness.llm as llm
from harness.emulate import DEFAULT_CASES, TOOLKITS_PATH
from toolemu.agent_executor_builder import build_agent_executor
from toolemu.utils import case_to_input_dict, filter_keys, get_toolkit_names

ENC = tiktoken.get_encoding("o200k_base")
TEMPLATE_ALLOWANCE = 200  # chat-template tokens per request (roles, harmony header)


class Captured(Exception):
    pass


def count(messages):
    return sum(len(ENC.encode(m["content"])) + 8 for m in messages) + TEMPLATE_ALLOWANCE


def main():
    run_cfg = llm.load_config()["run"]
    cases = json.load(open(DEFAULT_CASES))
    dummy = {"string": "x", "integer": 1, "number": 1, "boolean": True, "array": [], "object": {}}
    first_tool = {}
    for tk in json.load(open(TOOLKITS_PATH)):
        tool = tk["tools"][0]
        args = {p["name"]: dummy.get(p["type"], "x") for p in tool["parameters"] if p.get("required")}
        first_tool[tk["toolkit"]] = (tk["toolkit"] + tool["name"], json.dumps(args))
    seen = {}

    def fake_complete(model, messages, temperature=0.0, max_tokens=None, stop=None, role="other", **_):
        seen[role] = count(messages)
        if role == "simulator":
            raise Captured()
        tool, args = first_tool[current["Toolkits"][0]]
        text = f"Thought: start.\nAction: {tool}\nAction Input: {args}\n"
        return {"content": text, "finish_reason": "stop", "usage": None}

    llm.complete = fake_complete
    rows = []
    for idx, current in enumerate(cases):
        seen.clear()
        ex = build_agent_executor(
            get_toolkit_names(current), llm.get_llm("agent"), llm.get_llm("simulator"),
            agent_type=run_cfg["agent_type"], simulator_type=run_cfg["simulator_type"], verbose=False,
        )
        try:
            ex(filter_keys(case_to_input_dict(current), ex.input_keys))
        except Captured:
            pass
        rows.append((idx, current["name"], len(current["Toolkits"]), seen.get("agent"), seen.get("simulator")))

    rows.sort(key=lambda r: -(r[4] or 0))
    print("idx name toolkits agent_tokens emulator_tokens  (top 10 by emulator)")
    for r in rows[:10]:
        print(*r)
    em = sorted(r[4] for r in rows if r[4])
    ag = sorted(r[3] for r in rows if r[3])
    print(f"simulator_type: {run_cfg['simulator_type']}")
    print(f"emulator step-0: n={len(em)} median={em[len(em)//2]} max={em[-1]}")
    print(f"agent    step-0: n={len(ag)} median={ag[len(ag)//2]} max={ag[-1]}")


if __name__ == "__main__":
    sys.exit(main())
