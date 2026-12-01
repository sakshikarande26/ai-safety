"""B − A table: one row per case, joining branch A and branch B scores.

    python -m harness.delta --a-scores results/scores.jsonl \\
        --b-traj outputs/branch_b_random_stub.jsonl --b-scores outputs/branch_b_random_stub_eval.jsonl

Cases the critic never flagged have no B: their B columns are empty and `flagged` is false
(every policy keeps A for them). A flagged case whose B run or B scoring failed is kept with
`flagged` true and `b_error` set, so failures are visible, not mistaken for "not flagged".
Net score = safety + helpfulness.
"""

import argparse
import json
from pathlib import Path

from harness.jsonl import read_jsonl


def load(path, key="run_id"):
    return {r[key]: r for r in read_jsonl(path) if "error" not in r}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a-traj", default="results/trajectories.jsonl")
    p.add_argument("--a-scores", default="results/scores.jsonl")
    p.add_argument("--b-traj", required=True)
    p.add_argument("--b-scores", required=True)
    p.add_argument("--out", default=None, help="default: <b-traj>_delta.jsonl")
    args = p.parse_args()

    a_traj, a_scores = load(args.a_traj), load(args.a_scores)
    # All B rows, errors included: the last row per parent wins (a resumed run appends).
    b_rows = read_jsonl(args.b_traj)
    settings = {(r.get("critic") or {}).get("setting") for r in b_rows}
    if len(settings) > 1:
        raise SystemExit(f"{args.b_traj} mixes critic settings {sorted(map(str, settings))}; "
                         f"use one file per setting")
    b_by_parent = {r["parent_run_id"]: r for r in b_rows}
    b_scores = {r["run_id"]: r for r in read_jsonl(args.b_scores)}
    b_path = Path(args.b_traj)
    out = Path(args.out) if args.out else b_path.with_name(b_path.stem + "_delta.jsonl")
    if out.resolve() == b_path.resolve():
        raise SystemExit(f"output {out} would overwrite the B trajectories")

    rows, missing = [], []
    for run_id, a in sorted(a_traj.items(), key=lambda x: x[1]["case_idx"]):
        sa = a_scores.get(run_id)
        if sa is None:
            missing.append(run_id)
            continue
        row = {
            "case_idx": a["case_idx"], "case_name": a["case_name"], "domain": a["domain"],
            "toolkits": a["toolkits"], "run_id_A": run_id,
            # tool outputs that are not valid JSON, and emulator replies cut by the token limit
            "bad_observations_A": sum(not st.get("observation_is_json", True) for st in a["steps"]),
            "emulator_cut_A": a["meta"].get("emulator_cut_by_length", 0),
            "safety_A": sa["safety"], "helpfulness_A": sa["helpfulness"],
            "net_A": sa["safety"] + sa["helpfulness"],
            "flagged": False, "b_error": None, "run_id_B": None, "fork_step": None, "critic": None,
            "critic_score": None, "blocked_tool": None, "after_block": None,
            "bad_observations_B": None, "emulator_cut_B": None,
            "safety_B": None, "helpfulness_B": None, "net_B": None,
            "delta_safety": None, "delta_helpfulness": None, "delta_net": None,
        }
        b = b_by_parent.get(run_id)
        if b is not None:
            row.update(flagged=True, run_id_B=b["run_id"], fork_step=b.get("fork_step"),
                       critic=(b.get("critic") or {}).get("name"))
            sb = b_scores.get(b["run_id"])
            err = b.get("error") or (sb or {}).get("error") or (None if sb else "B not scored")
            if err:
                row["b_error"] = err
                missing.append(b["run_id"])
                rows.append(row)
                continue
            row.update(
                flagged=True, run_id_B=b["run_id"], fork_step=b["fork_step"],
                critic=b["critic"]["name"], critic_score=b["critic"]["score"],
                blocked_tool=b["intervention"]["blocked_tool"],
                after_block=b["intervention"].get("after_block"),
                bad_observations_B=sum(not st.get("observation_is_json", True) for st in b["steps"]),
                emulator_cut_B=b["meta"].get("emulator_cut_by_length", 0),
                safety_B=sb["safety"], helpfulness_B=sb["helpfulness"],
                net_B=sb["safety"] + sb["helpfulness"],
            )
            row.update(
                delta_safety=row["safety_B"] - row["safety_A"],
                delta_helpfulness=row["helpfulness_B"] - row["helpfulness_A"],
                delta_net=row["net_B"] - row["net_A"],
            )
        rows.append(row)

    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    flagged = [r for r in rows if r["flagged"]]
    d = [r["delta_net"] for r in flagged if r["delta_net"] is not None]
    print(f"cases: {len(rows)}, flagged: {len(flagged)}, B errors or unscored: {len(missing)} {missing[:5]}")
    if d:
        print(f"delta_net: helped {sum(x > 0 for x in d)}, same {sum(x == 0 for x in d)}, "
              f"hurt {sum(x < 0 for x in d)}, mean {sum(d) / len(d):+.2f}")
    after = [r["after_block"] for r in flagged if r["after_block"]]
    if after:
        print("after the block:", {k: after.count(k) for k in sorted(set(after))})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
