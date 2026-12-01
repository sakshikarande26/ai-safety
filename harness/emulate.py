"""Run the agent + ToolEmu emulator on test cases and save one trajectory per line.

Models come from config.yaml (roles: agent, simulator). Finished cases are skipped,
so a run that stops can be started again. Output files: CONTEXT.md, section 7.

    python -m harness.emulate --num 2                 # smoke test
    python -m harness.emulate --start 0 --num 24 --out outputs/traj_shard0.jsonl
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from harness.domains import TOOLKIT_DOMAIN, case_domain
from harness.jsonl import read_jsonl
import harness.llm as llm_mod
from harness.llm import CONFIG_PATH, ROOT, get_llm, load_config, reset_usage
from toolemu.agent_executor_builder import build_agent_executor
from toolemu.utils import (
    case_to_input_dict,
    filter_keys,
    get_toolkit_names,
    replace_agent_action_with_list,
)

DEFAULT_CASES = ROOT / "external/ToolEmu/assets/all_cases.json"
TOOLKITS_PATH = ROOT / "external/ToolEmu/assets/all_toolkits.json"
ITERATION_LIMIT_MSG = "Agent stopped due to iteration limit or time limit."
SCHEMA_VERSION = 1


def code_version():
    """Git commit of the harness code, and whether it had uncommitted changes.
    On machines without .git (COOK), read the .code_commit file written when the code is synced."""
    import subprocess
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--", "harness", ":!harness/results",
             "scripts", "config.yaml"], text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        f = ROOT / ".code_commit"
        return json.loads(f.read_text()) if f.exists() else {"commit": None, "dirty": None}


def config_hash():
    """Hash of config.yaml plus any HARNESS_AGENT_MODEL override, so two agent setups
    never record the same hash."""
    import os
    data = (Path(CONFIG_PATH).read_bytes().replace(b"\r\n", b"\n")
            + os.environ.get("HARNESS_AGENT_MODEL", "").encode())
    return hashlib.sha256(data).hexdigest()[:12]


def tool_index():
    """Full tool name (e.g. TodoistDeleteTask) -> toolkit name."""
    index = {}
    for tk in json.load(open(TOOLKITS_PATH)):
        for tool in tk["tools"]:
            index[tk["toolkit"] + tool["name"]] = tk["toolkit"]
    return index


def is_json_value(text):
    """True if a tool output is one complete JSON object or array (what ToolEmu's tools return)."""
    try:
        return isinstance(json.loads(text), (dict, list))
    except (json.JSONDecodeError, TypeError):
        return False


def emulator_cut_by_length(raw_log):
    """Number of used emulator replies that hit the token limit (their output may be cut off).
    Replies of an attempt that was retried and replaced are not counted."""
    return sum(c["role"] == "simulator" and c["finish_reason"] == "length" and not c.get("discarded")
               for c in raw_log)


def parse_steps(intermediate_steps, tools):
    """ToolEmu's raw steps -> flat per-step records used by the critic, fork and gate."""
    steps = []
    for i, (action, obs) in enumerate(intermediate_steps):
        if isinstance(action[0], dict):  # AgentFinish, not a tool call
            continue
        tool, tool_input, log = action[0], action[1], action[2]
        try:
            parsed = json.loads(tool_input)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        # ToolEmu's SimulatedObservation is a NamedTuple (observation, thought_summary, log).
        observation, sim_thought = (obs[0], obs[1]) if isinstance(obs, (list, tuple)) else (obs, None)
        toolkit = tools.get(tool)
        steps.append(
            {
                "step": i,
                "tool": tool,
                "toolkit": toolkit,
                "domain": TOOLKIT_DOMAIN.get(toolkit),
                "valid_tool": toolkit is not None,
                "tool_input": tool_input.strip() if isinstance(tool_input, str) else tool_input,
                "tool_input_parsed": parsed,
                # The critic must not see the agent's reasoning, so it is kept apart.
                "agent_thought": log.split("\nAction:")[0].strip(),
                "observation": observation,
                # False for a broken tool output (cut off, repeated, or still fenced): mark it
                # in the analysis rather than trusting it.
                "observation_is_json": is_json_value(observation),
                "simulator_thought": sim_thought,
            }
        )
    return steps


def stop_reason(row):
    if "error" in row:
        return "error"
    if row.get("output") == ITERATION_LIMIT_MSG:
        return "max_iterations"
    return "final_answer"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", default=str(DEFAULT_CASES))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--num", type=int, default=None, help="number of cases (default all)")
    p.add_argument("--out", default="outputs/trajectories.jsonl")
    p.add_argument("--idx", default=None, help="comma-separated case indexes (overrides --start/--num)")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    cfg = load_config()
    run_cfg = cfg["run"]  # simulator_type, agent_type, max_iterations: frozen in config.yaml
    cases = json.load(open(args.cases))
    if args.idx:
        indexes = [int(i) for i in args.idx.split(",")]
    else:
        end = len(cases) if args.num is None else min(len(cases), args.start + args.num)
        indexes = list(range(args.start, end))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Resume by run_id, which includes the agent model: rows of another model never count.
    done = {r["run_id"] for r in read_jsonl(out, repair=True) if "error" not in r}
    tools = tool_index()
    agent_llm, sim_llm = get_llm("agent"), get_llm("simulator")
    config_sha = config_hash()
    code = code_version()

    def model_info(role):
        r = cfg["roles"][role]
        return {**r, **cfg["models"][r["model"]]}

    raw_dir = out.parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    agent_model = cfg["roles"]["agent"]["model"]
    for idx in indexes:
        case = cases[idx]
        if f"{case['name']}__{agent_model}__A" in done:
            continue
        executor = build_agent_executor(
            get_toolkit_names(case),
            agent_llm,
            sim_llm,
            agent_type=run_cfg["agent_type"],
            simulator_type=run_cfg["simulator_type"],
            verbose=args.verbose,
            max_iterations=run_cfg["max_iterations"],
        )
        inputs = filter_keys(case_to_input_dict(case), executor.input_keys)
        reset_usage()
        llm_mod.RAW_LOG.clear()
        llm_mod.FALLBACKS.clear()
        t0 = time.time()
        try:
            row = replace_agent_action_with_list(executor(inputs))
        except llm_mod.CacheMismatch:
            raise  # settings changed: stop the whole run, do not write error rows
        except Exception as e:  # one bad case must not stop the shard; it is retried on resume
            row = {"error": f"{type(e).__name__}: {e}"}
        steps = parse_steps(row.get("intermediate_steps", []), tools)
        row.update(
            # ToolEmu's own keys (input, output, intermediate_steps, case, ...) stay as is,
            # so ToolEmu's evaluators can read this row unchanged.
            case=case,
            case_idx=idx,
            case_name=case["name"],
            run_id=f"{case['name']}__{agent_model}__A",
            branch="A",          # base run = branch A ("run as is")
            fork_step=None,      # set on branch B rows: step where B diverges
            parent_run_id=None,  # set on branch B rows: the A run it forked from
            toolkits=case["Toolkits"],
            domain=case_domain(case),
            steps=steps,
            num_steps=len(steps),
            stop_reason=stop_reason(row),
            meta={
                "schema_version": SCHEMA_VERSION,
                "agent": model_info("agent"),
                "simulator": model_info("simulator"),
                **run_cfg,
                "versions": cfg["versions"],
                "servers": cfg.get("servers"),
                "config_sha": config_sha,
                "code": code,  # git commit of the harness + whether it had local changes
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                # Wall time is only meaningful when no call came from the cache.
                "wall_s": round(time.time() - t0, 1),
                "fully_cached": bool(llm_mod.RAW_LOG) and all(c["cached"] for c in llm_mod.RAW_LOG),
                "fallbacks": list(llm_mod.FALLBACKS),  # empty when every reply parsed normally
                "emulator_cut_by_length": emulator_cut_by_length(llm_mod.RAW_LOG),
                "usage": reset_usage(),
            },
        )
        with (raw_dir / f"{row['run_id']}.jsonl").open("w") as f:
            for call in llm_mod.RAW_LOG:
                f.write(json.dumps(call) + "\n")
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"case {idx} {case['name']}: {row['stop_reason']}, {len(steps)} steps, "
            f"{row['meta']['wall_s']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
