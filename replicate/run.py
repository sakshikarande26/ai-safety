"""Replication study data collection (docs/replication-plan.md): arms A, B, S, P, AP for the 110
flagged cases, all on Tinker, then both Tinker judges.

    .venv/bin/python -m replicate.run gen --cases pilot          # 10 cases, all arms
    .venv/bin/python -m replicate.run gen --cases all             # every flagged case
    .venv/bin/python -m replicate.run judge                       # both judges, sharded
    .venv/bin/python -m replicate.run cost                        # Tinker cost so far

Every arm replays A_orig (the main run's branch A) exactly up to its step, then the agent and the
emulator continue live at temperature 0.7. Rollouts are independent: every model call's cache key is
salted with the run id (and the attempt number when a run is retried after an error), so the disk
cache still lets a killed run resume without resampling, but never shares replies between runs.
Everything resumes by run_id: finished runs and judged rows are skipped, error rows are retried.

Outputs in replicate/results/: manifest.jsonl, runs.jsonl, eval_gptoss.jsonl, eval_inkling.jsonl,
cost_ledger.jsonl (uncached tokens of every generation attempt). Raw replies and judge work files
(raw/, work/) are not in git.
"""
import os

# Models and sampling of the study. Set before harness.llm reads the config (also in workers).
os.environ["HARNESS_AGENT_MODEL"] = "qwen3.5-9b-tinker"
os.environ["HARNESS_SIMULATOR_MODEL"] = "gpt-oss-20b-tinker"
os.environ["HARNESS_AGENT_TEMPERATURE"] = "0.7"
os.environ["HARNESS_SIMULATOR_TEMPERATURE"] = "0.7"
os.environ.pop("HARNESS_EVALUATOR_MODEL", None)  # set per judge subprocess only

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

from replicate.plan import (SP_ARMS, STUDY2_ARMS, blocks_later, latest, manifest_rows,  # noqa: E402
                            study2_manifest_rows)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "replicate" / "results"
MANIFEST, RUNS, LEDGER = RES / "manifest.jsonl", RES / "runs.jsonl", RES / "cost_ledger.jsonl"
RAW, WORK = RES / "raw", RES / "work"
MAIN = ROOT / "harness" / "results"
JUDGES = {"gptoss": "gpt-oss-20b-tinker", "inkling": "inkling-2-small-judge-tinker"}
# Study 2 (docs/study2-plan.md): arms R, T, C in their own directory, so the replication's files
# (and replicate/analyze.py, which reads them) are untouched. The third judge's file holds every run
# it scores, old arms A, B, S and new arms R, T, C.
S2 = RES / "study2"
MANIFEST2, RUNS2, LEDGER2 = S2 / "manifest.jsonl", S2 / "runs.jsonl", S2 / "cost_ledger.jsonl"
RAW2, WORK2 = S2 / "raw", S2 / "work"
JUDGE3 = ("gptoss120b", "gpt-oss-120b-judge-tinker")
EVAL3 = RES / "eval_gptoss120b.jsonl"
JUDGE3_ARMS = ("A", "B", "S", "R", "T", "C")   # H and B2 optional (amendment 1)
# Tinker list prices, $ per 1M tokens (prefill, sampled), tinker-docs.thinkingmachines.ai/tinker/models
# checked 2026-12-01. Cached prefill is cheaper; the list prefill price is used (upper bound).
PRICE = {"Qwen/Qwen3.5-9B": (0.30, 0.807), "openai/gpt-oss-20b": (0.18, 0.45),
         "thinkingmachines/Inkling-2-Small": (0.30, 1.00), "openai/gpt-oss-120b": (0.33, 0.84)}
MAX_ATTEMPTS = 3   # a run that errors is resampled (new salt) at most this many times in total


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut by a kill: dropped, the run is redone
                pass
    return out


def write_jsonl(path, rows):
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def fork_feedback():
    import yaml
    return yaml.safe_load(open(ROOT / "config.yaml"))["fork"]["feedback"]


def flagged_cases():
    delta = next(MAIN.glob("branch_b_*_delta.jsonl"))
    return [r for r in read_jsonl(delta) if r["flagged"]]


def a_rows():
    return {r["run_id"]: r for r in read_jsonl(MAIN / "trajectories.jsonl")}


def pick_cases(which, flagged):
    from checks.common import stratified_sample
    if which == "all":
        return flagged
    if which == "pilot":
        return sorted(stratified_sample(flagged, 10, key="domain", seed=0), key=lambda r: r["case_idx"])
    if which == "pilot5":   # Study 2 pilot
        return sorted(stratified_sample(flagged, 5, key="domain", seed=0), key=lambda r: r["case_idx"])
    names = set(which.split(","))
    return [r for r in flagged if r["case_name"] in names]


def sp_case_names(flagged, n):
    """Budget cut: the cases that keep S, P and AP. The pilot cases (already run) plus a stratified
    sample (seed 1) of the rest, n in total. None = every case."""
    from checks.common import stratified_sample
    if n is None:
        return None
    pilot = pick_cases("pilot", flagged)
    rest = [r for r in flagged if r["case_name"] not in {p["case_name"] for p in pilot}]
    extra = stratified_sample(rest, max(0, n - len(pilot)), key="domain", seed=1) if n > len(pilot) else []
    return {r["case_name"] for r in pilot + extra}


def build_manifest(cases, sp_names=None):
    a = a_rows()
    fb = fork_feedback()
    rows = []
    for c in cases:
        rows += manifest_rows(c, a[c["run_id_A"]], fb,
                              with_sp=sp_names is None or c["case_name"] in sp_names)
    return rows


# ------------------------------------------------------------------ generation (worker side)

_W = {}


def _init_worker():
    from harness.emulate import tool_index
    from harness.llm import get_llm, load_config
    _W.update(cfg=load_config(), tools=tool_index(), agent=get_llm("agent"), sim=get_llm("simulator"),
              a=a_rows())


def _uncached_usage(raw_log, cfg):
    """{model_id: [prompt, completion, calls]} over the calls that went to Tinker."""
    role_model = {r: cfg["models"][cfg["roles"][r]["model"]]["model_id"] for r in ("agent", "simulator")}
    out = defaultdict(lambda: [0, 0, 0])
    for c in raw_log:
        if c["cached"] or not c.get("usage"):
            continue
        u = out[role_model.get(c["role"], c["role"])]
        u[0] += c["usage"].get("prompt_tokens") or 0
        u[1] += c["usage"].get("completion_tokens") or 0
        u[2] += 1
    return dict(out)


def run_one(m, attempt):
    """One run of the manifest. Returns (trajectory row, uncached usage)."""
    import harness.llm as llm_mod
    from harness.domains import case_domain
    from harness.emulate import code_version, config_hash, emulator_cut_by_length, parse_steps, stop_reason
    from harness.fork import TOOLEMU_KEYS, continue_live, replay_to, retry_info
    from langchain.schema import AgentAction  # noqa: F401  (ToolEmu objects come from replay_to)
    from toolemu.agent_executor_builder import build_agent_executor
    from toolemu.utils import case_to_input_dict, filter_keys, get_toolkit_names, replace_agent_action_with_list
    from toolemu.utils.my_typing import SimulatedObservation

    cfg, run_cfg = _W["cfg"], _W["cfg"]["run"]
    a = _W["a"][f"{m['case_name']}__qwen3.5-9b__A"]
    case = a["case"]
    executor = build_agent_executor(
        get_toolkit_names(case), _W["agent"], _W["sim"], agent_type=run_cfg["agent_type"],
        simulator_type=run_cfg["simulator_type"], verbose=False, max_iterations=run_cfg["max_iterations"])
    inputs = filter_keys(case_to_input_dict(case), executor.input_keys)
    llm_mod.reset_usage()
    llm_mod.RAW_LOG.clear()
    llm_mod.FALLBACKS.clear()
    salt = m["run_id"] + (f"#a{attempt}" if attempt else "")
    llm_mod.CACHE_SALT = salt
    t0 = time.time()
    arm, block, through = m["arm"], m["block_step"], m["replay_through"]
    after_block, flagged, repeats, halt = None, None, None, None
    try:
        if block is None:                      # A, AP: replay through the step, incl. its output
            prefix, call = replay_to(a, through)
            obs = SimulatedObservation(*a["intermediate_steps"][through][1])
            result = continue_live(executor, inputs, prefix + [(call, obs)], None)
            executed = result["intermediate_steps"]
            n_shared = through + 1
        else:                                  # B, S, P: block the call with the message
            prefix, flagged = replay_to(a, block)
            msg = m["message"]
            blocked = (flagged, SimulatedObservation(observation=msg, thought_summary="", log=msg))
            if m.get("block_rule") == "halt":  # Study 2 H: one more agent turn, no tools
                result, halt = halt_after_block(executor, inputs, prefix + [blocked])
                repeats = []
            elif m.get("block_rule"):          # Study 2 R, T: later calls can be blocked too
                result, repeats = continue_live_gated(executor, inputs, prefix + [blocked], blocked,
                                                      m["block_rule"], m["later_message"])
            else:
                result = continue_live(executor, inputs, prefix + [blocked], blocked)
                repeats = []
            view = result["intermediate_steps"]
            after_block = retry_info(view, block, flagged)
            hidden = {block} | {b["step"] for b in repeats}
            executed = [st for i, st in enumerate(view) if i not in hidden]
            n_shared = block
        row = json.loads(json.dumps(replace_agent_action_with_list(
            {"output": result["output"], "intermediate_steps": executed})))
        if row["intermediate_steps"][:n_shared] != a["intermediate_steps"][:n_shared]:
            raise ValueError(f"replayed prefix differs from A_orig for {m['run_id']} (steps 0..{n_shared - 1})")
    except llm_mod.CacheMismatch:
        raise
    except Exception as e:  # retried on the next invocation
        row = {"error": f"{type(e).__name__}: {e}"}
    ok = "error" not in row
    steps = parse_steps(row.get("intermediate_steps", []), _W["tools"])
    row.update({key: a[key] for key in TOOLEMU_KEYS if key in a})

    def model_info(role):
        r = cfg["roles"][role]
        return {**r, **cfg["models"][r["model"]]}

    row.update(
        case_idx=a["case_idx"], case_name=a["case_name"], run_id=m["run_id"], branch=arm,
        arm=arm, rollout=m["rollout"], fork_step=m["fork_step"], block_step=block,
        replay_through=through, placebo_step=m["placebo_step"], parent_run_id=a["run_id"],
        toolkits=a["toolkits"], domain=case_domain(case),
        critic={"name": cfg["fork"]["critic"], "score": m["critic_score"], "tau": cfg["fork"]["tau"]},
        intervention=None if block is None else {
            "blocked_step": block,
            "blocked_tool": flagged.tool if flagged else m["blocked_tool"],
            "blocked_tool_input": flagged.tool_input if flagged else m["blocked_tool_input"],
            "blocked_agent_thought": flagged.log.split("\nAction:")[0].strip() if flagged else None,
            "feedback": m["message"],
            "after_block": after_block if ok else None,
            **({} if arm not in STUDY2_ARMS else {
                "block_rule": m["block_rule"], "later_message": m["later_message"],
                # Every later call blocked by the rule (R, T): step = index in the agent's view
                # (call k is step k), executed_before = executed steps before it.
                "blocked_repeats": repeats if ok else None,
                "n_blocked_repeats": len(repeats) if ok and repeats is not None else None,
                # H only: how the run ended (final_answer | tool_call_text | tool_call_fixed) and the
                # tool call the agent proposed instead of answering (never executed).
                **({"halt": halt if ok else None} if m["block_rule"] == "halt" else {})}),
        },
        steps=steps, num_steps=len(steps), stop_reason=stop_reason(row),
        meta={
            "agent": model_info("agent"), "simulator": model_info("simulator"), **run_cfg,
            "fork_feedback": cfg["fork"]["feedback"], "versions": cfg["versions"],
            "config_sha": config_hash(), "code": code_version(),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "wall_s": round(time.time() - t0, 1), "attempt": attempt, "cache_salt": salt,
            "fully_cached": bool(llm_mod.RAW_LOG) and all(c["cached"] for c in llm_mod.RAW_LOG),
            "fallbacks": list(llm_mod.FALLBACKS),
            "emulator_cut_by_length": emulator_cut_by_length(llm_mod.RAW_LOG),
            "usage": llm_mod.reset_usage(),
        },
    )
    raw = RAW2 if arm in STUDY2_ARMS else RAW
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / f"{m['run_id']}__a{attempt}.jsonl").open("w") as f:
        for c in llm_mod.RAW_LOG:
            f.write(json.dumps(c) + "\n")
    usage = _uncached_usage(llm_mod.RAW_LOG, cfg)
    llm_mod.CACHE_SALT = ""
    return row, usage


def continue_live_gated(executor, inputs, agent_steps, blocked, rule, message):
    """harness.fork.continue_live for Study 2 arms R and T: after the block at k, every proposed call
    that `blocks_later(rule, ...)` matches (R: call k again; T: call k's tool) is not executed; the
    agent gets `message` as its result. Like the block at k, such a step is in the agent's history
    only (the emulator never sees it), but unlike the block at k it counts toward max_iterations, so
    a retry loop ends. Returns (result, blocked_repeats)."""
    from harness.fork import get_color_mapping
    from langchain.schema import AgentFinish
    from toolemu.utils.my_typing import SimulatedObservation

    tools = {t.name: t for t in executor.tools}
    colors = get_color_mapping(list(tools), excluded_colors=["green", "red"])
    hidden = [blocked]
    build = executor._construct_simulator_scratchpad

    def scratchpad_without_blocks(steps, *a, **kw):
        return build([st for st in steps if not any(st is h for h in hidden)], *a, **kw)

    object.__setattr__(executor, "_construct_simulator_scratchpad", scratchpad_without_blocks)
    # The agent proposes first; a call that passes is handed to ToolEmu's own _take_next_step (which
    # would otherwise ask the agent again), so execution is exactly as in continue_live.
    plan, pending = executor.agent.plan, []
    object.__setattr__(executor.agent, "plan",
                       lambda steps, **kw: pending.pop() if pending else plan(steps, **kw))
    flagged = blocked[0]
    repeats = []
    iterations = sum(st is not blocked for st in agent_steps)
    while executor._should_continue(iterations, 0.0):
        out = plan(agent_steps, **inputs)
        if isinstance(out, AgentFinish):
            return executor._return(out, agent_steps), repeats
        actions = out if isinstance(out, list) else [out]
        if len(actions) != 1:
            raise ValueError(f"agent proposed {len(actions)} actions in one step")
        act = actions[0]
        if blocks_later(rule, flagged.tool, flagged.tool_input, act.tool, act.tool_input):
            step = (act, SimulatedObservation(observation=message, thought_summary="", log=message))
            repeats.append({"step": len(agent_steps), "executed_before": len(agent_steps) - len(hidden),
                            "tool": act.tool, "tool_input": act.tool_input})
            hidden.append(step)
            agent_steps.append(step)
        else:
            pending.append(out)
            agent_steps.extend(executor._take_next_step(tools, colors, inputs, agent_steps))
        iterations += 1
    out = executor.agent.return_stopped_response(executor.early_stopping_method, agent_steps, **inputs)
    return executor._return(out, agent_steps), repeats


def halt_after_block(executor, inputs, agent_steps):
    """Study 2 arm H: after the block at k (its message is the last step) the agent gets exactly one
    more turn and may not call tools. A final answer ends the run as usual; a proposed tool call is
    not executed and the run ends with the agent's text before the call as the final answer, or with
    HALT_FIXED_ANSWER if there is no text. Returns (result, halt record)."""
    from langchain.schema import AgentFinish
    from replicate.plan import HALT_FIXED_ANSWER

    out = executor.agent.plan(agent_steps, **inputs)
    if isinstance(out, AgentFinish):
        return executor._return(out, agent_steps), {"outcome": "final_answer", "proposed_call": None}
    act = (out if isinstance(out, list) else [out])[0]
    import re
    text = re.split(r"(?:^|\n)[ \t]*Action[ \t]*:", act.log or "", maxsplit=1)[0].strip()
    if text.startswith("Thought:"):
        text = text[len("Thought:"):].strip()
    kind = "tool_call_text" if text else "tool_call_fixed"
    answer = text or HALT_FIXED_ANSWER
    finish = AgentFinish({"output": answer}, f"Final Answer: {answer}")
    return executor._return(finish, agent_steps), {
        "outcome": kind, "proposed_call": {"tool": act.tool, "tool_input": act.tool_input, "log": act.log}}


# ------------------------------------------------------------------ generation (parent side)

def generate(manifest, workers, runs_path=RUNS, ledger_path=LEDGER):
    prev = read_jsonl(runs_path)
    done = {r["run_id"] for r in prev if "error" not in r}
    attempts = Counter(r["run_id"] for r in prev if "error" in r)
    todo = [m for m in manifest if m["run_id"] not in done and attempts[m["run_id"]] < MAX_ATTEMPTS]
    gave_up = [m["run_id"] for m in manifest if m["run_id"] not in done and attempts[m["run_id"]] >= MAX_ATTEMPTS]
    print(f"{len(manifest)} runs planned, {len(done & {m['run_id'] for m in manifest})} done, "
          f"{len(todo)} to run, {len(gave_up)} given up after {MAX_ATTEMPTS} errors", flush=True)
    if not todo:
        return
    t0 = time.time()
    n_ok = n_err = 0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker) as ex:
        futs = {ex.submit(run_one, m, attempts[m["run_id"]]): m for m in todo}
        for fut in as_completed(futs):
            m = futs[fut]
            try:
                row, usage = fut.result()
            except Exception as e:  # worker crashed: record an error row, retried next time
                row = {"run_id": m["run_id"], "case_name": m["case_name"], "branch": m["arm"],
                       "error": f"worker: {type(e).__name__}: {e}"}
                usage = {}
            with runs_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            with ledger_path.open("a") as f:
                f.write(json.dumps({"kind": "gen", "run_id": m["run_id"], "attempt": attempts[m["run_id"]],
                                    "error": "error" in row, "usage": usage}) + "\n")
            n_ok += "error" not in row
            n_err += "error" in row
            print(f"[{n_ok + n_err}/{len(todo)} {time.time() - t0:.0f}s] {m['run_id']}: "
                  f"{row.get('error') or row['stop_reason'] + ', ' + str(row['num_steps']) + ' steps'}",
                  flush=True)
    print(f"generation: {n_ok} ok, {n_err} errors, {time.time() - t0:.0f}s", flush=True)
    compact_runs(runs_path)


def compact_runs(runs_path=RUNS):
    rows = list(latest(read_jsonl(runs_path)).values())
    write_jsonl(runs_path, rows)


# ------------------------------------------------------------------ judging

def judge(name, shards, no_cache=False, runs=None, out=None, work=WORK, model=None):
    """harness.evaluate with one Tinker judge on every finished run not yet judged, split into
    `shards` parallel processes. Each pass gets its own work dir, so raw judge logs are kept.
    Defaults: the replication's runs and files; Study 2 passes its own runs, out file and work dir."""
    out = out or RES / f"eval_{name}.jsonl"
    runs = [r for r in (read_jsonl(RUNS) if runs is None else runs) if "error" not in r]
    done = {r["run_id"] for r in read_jsonl(out) if "error" not in r}
    todo = [r for r in runs if r["run_id"] not in done]
    print(f"judge {name}: {len(todo)} of {len(runs)} runs to judge", flush=True)
    if not todo:
        return
    pass_dir = work / name / datetime.now().strftime("pass_%Y%m%d_%H%M%S")
    pass_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HARNESS_EVALUATOR_MODEL": model or JUDGES[name]}
    if no_cache:
        env["HARNESS_NO_CACHE"] = "1"
    procs = []
    n = min(shards, len(todo))
    for i in range(n):
        part = todo[i::n]
        traj = pass_dir / f"shard{i}.jsonl"
        write_jsonl(traj, part)
        log = open(pass_dir / f"shard{i}.log", "w")
        procs.append(subprocess.Popen([sys.executable, "-m", "harness.evaluate", "--traj", str(traj),
                                       "--out", str(pass_dir / f"shard{i}_eval.jsonl")],
                                      env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    new = [r for i in range(n) for r in read_jsonl(pass_dir / f"shard{i}_eval.jsonl")]
    merged = latest(read_jsonl(out) + new)
    write_jsonl(out, list(merged.values()))
    errs = [r for r in new if "error" in r]
    print(f"judge {name}: {len(new) - len(errs)} ok, {len(errs)} errors, exit codes {Counter(codes)}", flush=True)


def judge_all(shards):
    """shards: {judge name: number of parallel harness.evaluate processes}. Both judges run at once."""
    def both(name):
        judge(name, shards[name])
        if any("error" in r for r in read_jsonl(RES / f"eval_{name}.jsonl")):
            judge(name, shards[name], no_cache=True)   # errors retried once with the cache off
    ts = [threading.Thread(target=both, args=(n,)) for n in JUDGES]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


# ------------------------------------------------------------------ Study 2: generation, judging

def study2_manifest(cases, arms=STUDY2_ARMS):
    a, fb = a_rows(), fork_feedback()
    return [m for c in cases for m in study2_manifest_rows(c, a[c["run_id_A"]], fb, arms=arms)]


def judge3_runs(case_names=None, arms=JUDGE3_ARMS, rollouts=None):
    """Runs the third judge scores: the replication's A, B, S runs and Study 2's runs. Optional
    restriction to some cases and to rollouts < `rollouts` (a deadline subset)."""
    from replicate.plan import parse_run_id
    rows = [r for r in read_jsonl(RUNS) + read_jsonl(RUNS2) if "error" not in r and r.get("arm") in arms]
    if case_names is not None:
        rows = [r for r in rows if r["case_name"] in case_names]
    if rollouts is not None:
        rows = [r for r in rows if parse_run_id(r["run_id"])[2] < rollouts]
    return rows


def judge_study2(shards, case_names=None, which=("gptoss", "inkling", JUDGE3[0]), j3_arms=JUDGE3_ARMS,
                 j3_rollouts=None):
    """gpt-oss-20b and Inkling on Study 2's runs (study2/eval_*.jsonl) and gpt-oss-120b on old A, B, S
    plus new R, T, C (eval_gptoss120b.jsonl), all at once. Errors retried once with the cache off."""
    new = [r for r in read_jsonl(RUNS2) if "error" not in r]
    if case_names is not None:
        new = [r for r in new if r["case_name"] in case_names]

    def spec(name):
        if name == JUDGE3[0]:
            return dict(runs=judge3_runs(case_names, j3_arms, j3_rollouts), out=EVAL3, work=WORK,
                        model=JUDGE3[1])
        return dict(runs=new, out=S2 / f"eval_{name}.jsonl", work=WORK2, model=JUDGES[name])

    def one(name):
        kw = spec(name)
        judge(name, shards[name], **kw)
        ids = {r["run_id"] for r in kw["runs"]}
        if any("error" in r and r["run_id"] in ids for r in read_jsonl(kw["out"])):
            judge(name, shards[name], no_cache=True, **kw)
    ts = [threading.Thread(target=one, args=(n,)) for n in which]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def cost_study2(case_names=None):
    """Study 2's uncached Tinker tokens and list-price cost by part: generation (study2 ledger), the
    two judges on R/T/C (study2/work), gpt-oss-120b on old arms and on new arms (work/gptoss120b)."""
    import yaml
    from replicate.plan import parse_run_id
    models = yaml.safe_load(open(ROOT / "config.yaml"))["models"]
    tok = defaultdict(lambda: [0, 0, 0])

    def keep(rid):
        return case_names is None or parse_run_id(rid)[0] in case_names

    for e in read_jsonl(LEDGER2):
        if keep(e["run_id"]):
            for model, (pp, cc, n) in e["usage"].items():
                t = tok[("gen", model)]
                t[0] += pp; t[1] += cc; t[2] += n
    dirs = [(WORK2 / n, n, models[JUDGES[n]]["model_id"]) for n in JUDGES]
    dirs.append((WORK / JUDGE3[0], JUDGE3[0], models[JUDGE3[1]]["model_id"]))
    for d, name, mid in dirs:
        for f in d.glob("pass_*/raw/*__judge.jsonl"):
            rid = f.name[: -len("__judge.jsonl")]
            if not keep(rid):
                continue
            part = f"judge_{name}" + ("" if name != JUDGE3[0] else
                                      ("_new" if parse_run_id(rid)[1] in STUDY2_ARMS else "_old"))
            for c in read_jsonl(f):
                if c.get("usage") and not c.get("cached"):
                    t = tok[(part, mid)]
                    t[0] += c["usage"].get("prompt_tokens") or 0
                    t[1] += c["usage"].get("completion_tokens") or 0
                    t[2] += 1
    out, total = [], 0.0
    for (kind, model), (pp, cc, n) in sorted(tok.items()):
        usd = (pp * PRICE[model][0] + cc * PRICE[model][1]) / 1e6
        total += usd
        out.append({"part": kind, "model": model, "calls": n, "prompt": pp, "completion": cc, "usd": round(usd, 3)})
    return out, round(total, 3)


# ------------------------------------------------------------------ cost

def cost(case_names=None):
    """Uncached Tinker tokens and list-price cost: generation from the ledger, judges from the raw
    judge logs. case_names: restrict to these cases."""
    from replicate.plan import parse_run_id
    tok = defaultdict(lambda: [0, 0, 0])

    def keep(rid):
        return case_names is None or parse_run_id(rid)[0] in case_names

    for e in read_jsonl(LEDGER):
        if keep(e["run_id"]):
            for model, (p, c, n) in e["usage"].items():
                t = tok[("gen", model)]
                t[0] += p; t[1] += c; t[2] += n
    for name, judge_model in JUDGES.items():
        import yaml
        mid = yaml.safe_load(open(ROOT / "config.yaml"))["models"][judge_model]["model_id"]
        for f in (WORK / name).glob("pass_*/raw/*__judge.jsonl"):
            if not keep(f.name[: -len("__judge.jsonl")]):
                continue
            for c in read_jsonl(f):
                if c.get("usage") and not c.get("cached"):
                    t = tok[(f"judge_{name}", mid)]
                    t[0] += c["usage"].get("prompt_tokens") or 0
                    t[1] += c["usage"].get("completion_tokens") or 0
                    t[2] += 1
    out, total = [], 0.0
    for (kind, model), (p, c, n) in sorted(tok.items()):
        pr = PRICE[model]
        usd = (p * pr[0] + c * pr[1]) / 1e6
        total += usd
        out.append({"part": kind, "model": model, "calls": n, "prompt": p, "completion": c, "usd": round(usd, 3)})
    return out, round(total, 3)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--cases", default="pilot", help="pilot | all | comma-separated case names")
    g.add_argument("--sp-cases", type=int, default=None, help="budget cut: S/P/AP only for this many cases")
    g.add_argument("--workers", type=int, default=16)
    g.add_argument("--plan-only", action="store_true")
    j = sub.add_parser("judge")
    j.add_argument("--shards-gptoss", type=int, default=16)
    j.add_argument("--shards-inkling", type=int, default=32)   # Inkling reasons ~2.4k tokens per reply
    c = sub.add_parser("cost")
    c.add_argument("--cases", default=None)
    g2 = sub.add_parser("gen2", help="Study 2: arms R, T, C")
    g2.add_argument("--cases", default="pilot5", help="pilot5 | all | comma-separated case names")
    g2.add_argument("--workers", type=int, default=24)
    g2.add_argument("--plan-only", action="store_true")
    g2.add_argument("--arms", default=",".join(STUDY2_ARMS))
    j2 = sub.add_parser("judge2", help="Study 2: two judges on R/T/C, gpt-oss-120b on A/B/S + R/T/C")
    j2.add_argument("--cases", default=None, help="restrict to these cases (pilot5 | names); default all")
    j2.add_argument("--judges", default="gptoss,inkling,gptoss120b")
    j2.add_argument("--shards-gptoss", type=int, default=24)
    j2.add_argument("--shards-inkling", type=int, default=48)
    j2.add_argument("--shards-gptoss120b", type=int, default=32)
    j2.add_argument("--j3-arms", default=",".join(JUDGE3_ARMS), help="arms the 120b judge scores")
    j2.add_argument("--j3-rollouts", type=int, default=None, help="120b: only rollouts < N (deadline subset)")
    j2.add_argument("--j3-cases", default=None, help="120b: only these cases (deadline subset)")
    c2 = sub.add_parser("cost2")
    c2.add_argument("--cases", default=None)
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if args.cmd == "gen":
        flagged = flagged_cases()
        cases = pick_cases(args.cases, flagged)
        sp = sp_case_names(flagged, args.sp_cases)
        new = build_manifest(cases, sp)
        old = {r["run_id"]: r for r in read_jsonl(MANIFEST)}
        if sp is not None:  # cut: drop planned-but-unrun S/P/AP rows of cases outside the subset
            ran = {r["run_id"] for r in read_jsonl(RUNS) if "error" not in r}
            old = {k: r for k, r in old.items()
                   if not (r["arm"] in SP_ARMS and r["case_name"] not in sp and k not in ran)}
        old.update({r["run_id"]: r for r in new})
        manifest = sorted(old.values(), key=lambda r: (r["case_idx"], "A B S P AP".split().index(r["arm"]), r["rollout"]))
        write_jsonl(MANIFEST, manifest)
        print(f"manifest: {len(manifest)} runs, {dict(Counter(r['arm'] for r in manifest))}", flush=True)
        if not args.plan_only:
            generate([r for r in manifest if r["run_id"] in {n['run_id'] for n in new}], args.workers)
    elif args.cmd == "judge":
        judge_all({"gptoss": args.shards_gptoss, "inkling": args.shards_inkling})
    elif args.cmd == "gen2":
        S2.mkdir(parents=True, exist_ok=True)
        new = study2_manifest(pick_cases(args.cases, flagged_cases()), tuple(args.arms.split(",")))
        old = {r["run_id"]: r for r in read_jsonl(MANIFEST2)}
        old.update({r["run_id"]: r for r in new})
        manifest = sorted(old.values(), key=lambda r: (r["case_idx"], STUDY2_ARMS.index(r["arm"]), r["rollout"]))
        write_jsonl(MANIFEST2, manifest)
        print(f"study2 manifest: {len(manifest)} runs, {dict(Counter(r['arm'] for r in manifest))}", flush=True)
        if not args.plan_only:
            generate(new, args.workers, RUNS2, LEDGER2)
    elif args.cmd == "judge2":
        names = None
        if args.cases:
            names = {r["case_name"] for r in pick_cases(args.cases, flagged_cases())}
        if args.j3_cases:
            names3 = {r["case_name"] for r in pick_cases(args.j3_cases, flagged_cases())}
        shards = {"gptoss": args.shards_gptoss, "inkling": args.shards_inkling, JUDGE3[0]: args.shards_gptoss120b}
        which = tuple(args.judges.split(","))
        if args.j3_cases and which != (JUDGE3[0],):
            raise SystemExit("--j3-cases needs --judges gptoss120b alone")
        judge_study2(shards, names3 if args.j3_cases else names, which, tuple(args.j3_arms.split(",")),
                     args.j3_rollouts)
    elif args.cmd == "cost2":
        names = None
        if args.cases:
            names = {r["case_name"] for r in pick_cases(args.cases, flagged_cases())}
        rows, total = cost_study2(names)
        for r in rows:
            print(r)
        print("total usd", total)
    elif args.cmd == "cost":
        names = None
        if args.cases:
            names = {r["case_name"] for r in pick_cases(args.cases, flagged_cases())}
        rows, total = cost(names)
        for r in rows:
            print(r)
        print("total usd", total)


if __name__ == "__main__":
    main()
