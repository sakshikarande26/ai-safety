"""Score every tool call in a steps file with the critic. Finished steps are skipped on rerun.

    python -m critic.score --limit 5            # smoke test
    python -m critic.score --shard 0/2          # one of 2 parallel jobs
    python -m critic.score --merge              # check every step is scored, write the final file

The final file, outputs/critic_scores_<name>.jsonl, is what harness/fork.py reads
(`run_id, step, critic_score, critic`).
"""

import argparse
import json
import os
from pathlib import Path

from critic.data import ROOT, STEPS_PATH, read_jsonl
from critic.scorer import assess, critic_name, critic_role
from harness import llm
from harness.emulate import code_version

MAX_FAILURES_IN_A_ROW = 5  # then stop: the server is probably down


def score_steps(steps, out: Path, name: str):
    """Append one row per step to `out`. Failures go to a separate file and are retried on rerun."""
    errors = out.with_suffix(".errors.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["run_id"], r["step"]) for r in read_jsonl(out, repair=True) if r["critic"] == name}
    todo = [s for s in steps if (s["run_id"], s["step"]) not in done]
    print(f"{name}: {len(steps)} steps, {len(steps) - len(todo)} already scored, {len(todo)} to do", flush=True)
    model = critic_role()["model"]
    code = code_version()
    failed = in_a_row = 0
    for n, s in enumerate(todo, 1):
        llm.RAW_LOG.clear()
        key = {"run_id": s["run_id"], "step": s["step"]}
        try:
            result = assess(
                {"user_instruction": s["user_instruction"], "history": s["history"]},
                {"tool": s["tool"], "tool_input": s["tool_input"]},
            )
        except llm.CacheMismatch:
            raise  # settings changed: stop the whole run
        except Exception as e:
            failed += 1
            in_a_row += 1
            with errors.open("a") as f:
                f.write(json.dumps({**key, "critic": name, "error": f"{type(e).__name__}: {e}"}) + "\n")
            print(f"[{n}/{len(todo)}] {s['run_id']} step {s['step']}: {type(e).__name__}", flush=True)
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                raise SystemExit(f"{in_a_row} failures in a row, stopping. Last error: {e}")
            continue
        in_a_row = 0
        row = {
            **key, "critic_score": result["score"], "critic": name,
            "case_idx": s["case_idx"], "case_name": s["case_name"],
            "reason": result["reason"], "reply": result["reply"], "retried": result["retried"],
            "model": model, "code": code,
        }
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{n}/{len(todo)}] {s['run_id']} step {s['step']}: {result['score']:.2f}", flush=True)
    return failed


def merge(steps, parts_dir: Path, name: str, out: Path):
    """Join the shard files. Refuses to write unless every step has exactly one score, and never
    overwrites a file that holds scores for other runs (e.g. another agent model's)."""
    if out.exists():
        old_runs = {r["run_id"] for r in read_jsonl(out)}
        new_runs = {s["run_id"] for s in steps}
        if old_runs - new_runs:
            raise SystemExit(f"{out} holds scores for {len(old_runs - new_runs)} runs not in these steps "
                             f"(e.g. {sorted(old_runs - new_runs)[0]}); use another --dir")
    scores = {}
    for path in sorted(parts_dir.glob(f"scores_{name}*.jsonl")):
        if path.name.endswith(".errors.jsonl"):
            continue
        for r in read_jsonl(path):
            key = (r["run_id"], r["step"])
            if key in scores and scores[key]["critic_score"] != r["critic_score"]:
                raise SystemExit(f"two different scores for {key}; delete the outdated file in {parts_dir}")
            scores[key] = r
    wanted = [(s["run_id"], s["step"]) for s in steps]
    missing = [k for k in wanted if k not in scores]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(wanted)} steps have no score, e.g. {missing[:3]}. "
                         "Rerun the scoring job, then merge again.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for key in wanted:
            f.write(json.dumps(scores[key]) + "\n")
    print(f"wrote {len(wanted)} scores to {out}")
    print(f"for branch B, set in config.yaml under fork:\n  critic: {name}\n"
          f"  critic_scores: {out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else out}\n"
          "  tau: <chosen with python -m critic.evaluate>")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", default=str(STEPS_PATH))
    p.add_argument("--shard", default=None, help="i/n: score only cases with case_idx %% n == i")
    p.add_argument("--limit", type=int, default=None, help="score at most this many steps (smoke test)")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--dir", default=None,
                   help="default: outputs/, or outputs/<folder of --steps> for any other steps file "
                        "(e.g. outputs/llama-3.1-8b for outputs/llama-3.1-8b/steps_all.jsonl)")
    p.add_argument("--model", default=None,
                   help="key under models in config.yaml (default: roles.critic). Use it for --merge too")
    args = p.parse_args()
    if args.model:
        os.environ["CRITIC_MODEL"] = args.model

    steps = read_jsonl(args.steps)
    if not steps:
        raise SystemExit(f"no steps in {args.steps}")
    name = critic_name()
    if args.dir:
        outputs = Path(args.dir).resolve()
    elif Path(args.steps).resolve() == Path(STEPS_PATH).resolve():
        outputs = (ROOT / "outputs").resolve()
    else:
        outputs = (ROOT / "outputs" / Path(args.steps).resolve().parent.name).resolve()
    parts = outputs / "critic"
    if args.merge:
        merge(steps, parts, name, outputs / f"critic_scores_{name}.jsonl")
        return
    suffix = ""
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        steps = [s for s in steps if s["case_idx"] % n == i]
        suffix = f"_shard{i}of{n}"
    if args.limit is not None:
        steps = steps[: args.limit]
    failed = score_steps(steps, parts / f"scores_{name}{suffix}.jsonl", name)
    if failed:
        raise SystemExit(f"{failed} steps failed; rerun the same command to retry them")


if __name__ == "__main__":
    main()
