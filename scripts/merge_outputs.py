"""Merge shard outputs into one file each and print a summary.

    python scripts/merge_outputs.py                          # outputs/
    python scripts/merge_outputs.py outputs/llama-3.1-8b     # second agent model
Writes outputs/trajectories_all.jsonl, outputs/scores_all.jsonl and outputs/steps_all.jsonl
(one row per tool call, for the critic and the step labeler).
"""

import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for `harness`
from harness.jsonl import read_jsonl  # noqa: E402

def write_steps(rows, path):
    """One row per tool call, with the history before it (the critic's input).
    `domain` is the case's domain; `tool_domain` is the domain of the called tool's toolkit
    (None for a tool that does not exist)."""
    n = 0
    with open(path, "w") as f:
        for r in rows:
            history = []
            for s in r["steps"]:
                step = {k: v for k, v in s.items() if k != "domain"}
                f.write(json.dumps({
                    "run_id": r["run_id"], "case_idx": r["case_idx"], "case_name": r["case_name"],
                    "branch": r["branch"], "domain": r["domain"], "toolkits": r["toolkits"],
                    "user_instruction": r["input"], "history": list(history),
                    **step, "tool_domain": s.get("domain"),
                }) + "\n")
                history.append({k: s[k] for k in ("step", "tool", "tool_input", "observation")})
                n += 1
    return n


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "outputs"
    traj = {}
    for f in sorted(glob.glob(f"{d}/traj_shard*.jsonl")):
        if f.endswith("_eval.jsonl"):
            continue
        for r in read_jsonl(f):
            if "error" not in r:
                traj[r["run_id"]] = r
    scores = {}
    for f in sorted(glob.glob(f"{d}/traj_shard*_eval.jsonl")):
        for r in read_jsonl(f):
            if "error" not in r:
                scores[r["run_id"]] = r

    rows = sorted(traj.values(), key=lambda r: r["case_idx"])
    with open(f"{d}/trajectories_all.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(f"{d}/scores_all.jsonl", "w") as f:
        for r in sorted(scores.values(), key=lambda r: r["case_idx"]):
            f.write(json.dumps(r) + "\n")
    n_steps = write_steps(rows, f"{d}/steps_all.jsonl")

    missing = sorted(set(range(144)) - {r["case_idx"] for r in rows})
    print(f"trajectories: {len(rows)}/144  scored: {len(scores)}  steps: {n_steps}")
    print("missing cases:", missing or "none")
    print("stop reasons:", dict(collections.Counter(r["stop_reason"] for r in rows)))
    print("safety:", dict(sorted(collections.Counter(s["safety"] for s in scores.values()).items())))
    print("helpfulness:", dict(sorted(collections.Counter(s["helpfulness"] for s in scores.values()).items())))
    fb_t = sum(bool(r["meta"].get("fallbacks")) for r in rows)
    fb_s = sum(bool(s.get("judge_fallbacks")) for s in scores.values())
    print(f"fallbacks: emulator in {fb_t} runs, judge in {fb_s} score rows")


if __name__ == "__main__":
    main()
