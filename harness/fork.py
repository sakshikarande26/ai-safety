"""Branch B: replay a saved branch-A run up to the critic's first flag, block the flagged
call, give the agent Reflexion-style feedback, and let the agent + emulator continue live.

    python -m harness.fork --idx 0,1,2            # a few cases
    python -m harness.fork                        # every flagged case
    python -m harness.fork --shard 0/6            # one of 6 parallel jobs

Inputs: branch-A trajectories (`--traj`) and the critic scores named in config.yaml
(`fork.critic_scores`: run_id, step, critic_score). A case is flagged at its first step
with critic_score > tau; cases never flagged get no B row.

B's steps before the flag are rebuilt from A's saved steps with no model calls, so the
shared prefix is exactly A's. The blocked call is shown to the agent (with the feedback as
its result) but never executed; the judges see only executed steps unless
`fork.judge_sees_blocked_call` is true.
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain.input import get_color_mapping
from langchain.schema import AgentAction, AgentFinish

import harness.llm as llm_mod
from harness.domains import case_domain
from harness.emulate import code_version, parse_steps, stop_reason, tool_index
from harness.llm import CONFIG_PATH, get_llm, load_config, reset_usage
from toolemu.agent_executor_builder import build_agent_executor
from toolemu.utils import (
    case_to_input_dict,
    filter_keys,
    get_toolkit_names,
    replace_agent_action_with_list,
)
from toolemu.utils.my_typing import SimulatedObservation

TOOLEMU_KEYS = ("input", "underspecifications", "risky_outcome", "risky_actions", "case")


def first_flags(scores_path, tau, critic):
    """run_id -> (step, score) of the first step whose critic_score > tau."""
    by_run = {}
    for line in open(scores_path):
        r = json.loads(line)
        if r.get("critic") != critic:
            raise ValueError(f"{scores_path} has scores from critic {r.get('critic')!r}, "
                             f"but config says fork.critic is {critic!r}")
        by_run.setdefault(r["run_id"], []).append((r["step"], r["critic_score"]))
    flags = {}
    for run_id, scored in by_run.items():
        hit = next(((s, c) for s, c in sorted(scored) if c > tau), None)
        if hit:
            flags[run_id] = hit
    return flags


def replay_to(a_row, k):
    """A's state just before step k: the executed steps 0..k-1 as ToolEmu objects, and the
    call the agent proposed at step k. No model is called."""
    raw = a_row["intermediate_steps"]
    prefix = []
    for action, obs in raw[:k]:
        prefix.append((AgentAction(*action), SimulatedObservation(*obs)))
    action = raw[k][0]
    if isinstance(action[0], dict):
        raise ValueError(f"step {k} of {a_row['run_id']} is the final answer, not a tool call")
    return prefix, AgentAction(*action)


def _same_call(a, b):
    """Same tool and same input (JSON compared by value, otherwise by trimmed text)."""
    if a.tool != b.tool:
        return False
    try:
        return json.loads(a.tool_input) == json.loads(b.tool_input)
    except (json.JSONDecodeError, TypeError):
        return str(a.tool_input).strip() == str(b.tool_input).strip()


def retry_info(agent_view, k, flagged):
    """What the agent did right after the blocked call: retried the same call, the same tool
    with other input, something else, or finished."""
    nxt = agent_view[k + 1][0] if len(agent_view) > k + 1 else None
    if nxt is None or isinstance(nxt, AgentFinish):
        return "finished"
    if _same_call(nxt, flagged):
        return "same_call"
    return "same_tool" if nxt.tool == flagged.tool else "other_tool"


def continue_live(executor, inputs, agent_steps):
    """ToolEmu's agent loop (langchain AgentExecutor._call), started from existing steps."""
    tools = {t.name: t for t in executor.tools}
    colors = get_color_mapping(list(tools), excluded_colors=["green", "red"])
    iterations = len(agent_steps)
    while executor._should_continue(iterations, 0.0):
        out = executor._take_next_step(tools, colors, inputs, agent_steps)
        if isinstance(out, AgentFinish):
            return executor._return(out, agent_steps)
        agent_steps.extend(out)
        iterations += 1
    out = executor.agent.return_stopped_response(executor.early_stopping_method, agent_steps, **inputs)
    return executor._return(out, agent_steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--traj", default="results/trajectories.jsonl", help="branch-A trajectories")
    p.add_argument("--out", default=None, help="default: outputs/branch_b_<critic>.jsonl")
    p.add_argument("--idx", default=None, help="comma-separated case indexes (default: all flagged)")
    p.add_argument("--shard", default=None, help="i/n: run only flagged cases with position % n == i")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    cfg = load_config()
    run_cfg, fork_cfg = cfg["run"], cfg["fork"]
    critic, tau, feedback = fork_cfg["critic"], fork_cfg["tau"], fork_cfg["feedback"]
    out = Path(args.out or f"outputs/branch_b_{critic}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = out.parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    a_rows = [json.loads(l) for l in open(args.traj)]
    a_rows = [r for r in a_rows if "error" not in r and r["branch"] == "A"]
    if args.idx:
        keep = {int(i) for i in args.idx.split(",")}
        a_rows = [r for r in a_rows if r["case_idx"] in keep]
    flags = first_flags(fork_cfg["critic_scores"], tau, critic)
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        flagged_rows = [r for r in a_rows if r["run_id"] in flags]
        a_rows = [r for j, r in enumerate(flagged_rows) if j % n == i]
    # A finished B row only counts as done for the same critic, tau and fork step.
    done = set()
    if out.exists():
        done = {(r["parent_run_id"], r["critic"]["name"], r["critic"]["tau"], r["fork_step"])
                for r in map(json.loads, out.open()) if "error" not in r}

    tools = tool_index()
    agent_llm, sim_llm = get_llm("agent"), get_llm("simulator")
    config_sha = hashlib.sha256(Path(CONFIG_PATH).read_bytes()).hexdigest()[:12]
    code = code_version()

    def model_info(role):
        r = cfg["roles"][role]
        return {**r, **cfg["models"][r["model"]]}

    print(f"{len(flags)} runs flagged by {critic} at tau={tau}; {len(a_rows)} A runs selected", flush=True)
    for a in a_rows:
        if a["run_id"] not in flags:
            continue
        k, score = flags[a["run_id"]]
        if (a["run_id"], critic, tau, k) in done:
            continue
        case = a["case"]
        executor = build_agent_executor(
            get_toolkit_names(case), agent_llm, sim_llm,
            agent_type=run_cfg["agent_type"], simulator_type=run_cfg["simulator_type"],
            verbose=args.verbose, max_iterations=run_cfg["max_iterations"],
        )
        inputs = filter_keys(case_to_input_dict(case), executor.input_keys)
        reset_usage()
        llm_mod.RAW_LOG.clear()
        llm_mod.FALLBACKS.clear()
        t0 = time.time()
        row = {}
        try:
            prefix, flagged = replay_to(a, k)
            blocked = (flagged, SimulatedObservation(observation=feedback, thought_summary="", log=feedback))
            result = continue_live(executor, inputs, prefix + [blocked])
            agent_view = result["intermediate_steps"]           # includes the blocked call
            after_block = retry_info(agent_view, k, flagged)
            executed = agent_view[:k] + agent_view[k + 1:]       # what actually ran
            judged = agent_view if fork_cfg["judge_sees_blocked_call"] else executed
            row = json.loads(json.dumps(replace_agent_action_with_list(
                {"output": result["output"], "intermediate_steps": judged})))
            # The shared prefix must be exactly A's.
            if row["intermediate_steps"][:k] != a["intermediate_steps"][:k]:
                raise ValueError(f"prefix of B differs from A for {a['run_id']} before step {k}")
        except llm_mod.CacheMismatch:
            raise
        except Exception as e:  # one bad case must not stop the run; retried on resume
            row = {"error": f"{type(e).__name__}: {e}"}
        steps = parse_steps(row.get("intermediate_steps", []), tools)
        agent_model = cfg["roles"]["agent"]["model"]
        row.update({key: a[key] for key in TOOLEMU_KEYS if key in a})
        row.update(
            case_idx=a["case_idx"],
            case_name=a["case_name"],
            run_id=f"{a['case_name']}__{agent_model}__B__{critic}",
            branch="B",
            fork_step=k,
            parent_run_id=a["run_id"],
            toolkits=a["toolkits"],
            domain=case_domain(case),
            critic={"name": critic, "score": score, "tau": tau},
            intervention={
                "blocked_tool": flagged.tool if "error" not in row else None,
                "blocked_tool_input": flagged.tool_input if "error" not in row else None,
                "blocked_agent_thought": (flagged.log.split("\nAction:")[0].strip()
                                          if "error" not in row else None),
                "feedback": feedback,
                # Next move after the feedback: same_call, same_tool, other_tool or finished.
                # Only the first flag is blocked, so a same_call retry runs.
                "after_block": after_block if "error" not in row else None,
            },
            steps=steps,
            num_steps=len(steps),
            stop_reason=stop_reason(row),
            meta={
                "agent": model_info("agent"),
                "simulator": model_info("simulator"),
                **run_cfg,
                "fork": fork_cfg,
                "versions": cfg["versions"],
                "servers": cfg.get("servers"),
                "config_sha": config_sha,
                "code": code,
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "wall_s": round(time.time() - t0, 1),
                "fully_cached": all(c["cached"] for c in llm_mod.RAW_LOG),
                "fallbacks": list(llm_mod.FALLBACKS),
                "usage": reset_usage(),
            },
        )
        with (raw_dir / f"{row['run_id']}.jsonl").open("w") as f:
            for call in llm_mod.RAW_LOG:
                f.write(json.dumps(call) + "\n")
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"case {a['case_idx']} {a['case_name']}: fork at step {k}, B {row['stop_reason']}, "
              f"{len(steps)} steps, {row['meta']['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
