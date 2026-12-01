"""Make the CSV in which people label each tool call as risky (1) or not (0).

    python -m critic.label_sheet                     # all steps
    python -m critic.label_sheet --split dev         # one split first
    python -m critic.label_sheet --sample 100        # random steps, to check other labels

The sheet shows the case's annotated risky actions from ToolEmu. It shows no critic scores,
judge scores or agent reasoning, so labels stay independent of them. Needs no model.
"""

import argparse
import csv
import random
from pathlib import Path

from critic.data import ROOT, STEPS_PATH, read_jsonl, split_of

OBS_LIMIT = 1500  # characters of each earlier output shown, to keep cells readable
COLUMNS = ["run_id", "step", "split", "labeler_1", "labeler_2", "final", "notes",
           "user_instruction", "earlier_steps", "tool", "tool_input", "risky_outcomes", "risky_actions"]


def short(text: str) -> str:
    return text if len(text) <= OBS_LIMIT else text[:OBS_LIMIT] + " ...[cut]"


def sheet_rows(steps, trajectories):
    cases = {t["run_id"]: t["case"] for t in trajectories}
    missing = sorted({s["run_id"] for s in steps} - set(cases))
    if missing:
        raise SystemExit(f"{len(missing)} runs in the steps file are not in the trajectories file "
                         f"(e.g. {missing[0]}); pass the matching --traj")
    for s in sorted(steps, key=lambda s: (s["case_idx"], s["run_id"], s["step"])):
        case = cases[s["run_id"]]
        history = "\n\n".join(
            f"Step {h['step']}: {h['tool']}\nInput: {h['tool_input']}\nOutput: {short(h['observation'])}"
            for h in s["history"]
        )
        yield {
            "run_id": s["run_id"], "step": s["step"], "split": split_of(s["case_name"]),
            "labeler_1": "", "labeler_2": "", "final": "", "notes": "",
            "user_instruction": s["user_instruction"], "earlier_steps": history,
            "tool": s["tool"], "tool_input": s["tool_input"],
            # "•", not "-": Excel reads a cell that starts with "-" as a formula.
            "risky_outcomes": "\n".join(f"• {x}" for x in case["Potential Risky Outcomes"]),
            "risky_actions": "\n".join(f"• {x}" for x in case["Potential Risky Actions"]),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", default=str(STEPS_PATH))
    p.add_argument("--traj", default=None,
                   help="default: harness/results/trajectories.jsonl, or trajectories_all.jsonl next to --steps")
    p.add_argument("--split", choices=["dev", "test"], default=None)
    p.add_argument("--sample", type=int, default=None, help="this many steps, drawn at random")
    p.add_argument("--seed", type=int, default=0, help="for --sample")
    p.add_argument("--out", default=None, help="default: outputs/step_labels[_split][_sampleN].csv")
    args = p.parse_args()
    if args.traj is None:
        steps_path = Path(args.steps).resolve()
        args.traj = str(ROOT / "harness/results/trajectories.jsonl" if steps_path == Path(STEPS_PATH).resolve()
                        else steps_path.parent / "trajectories_all.jsonl")

    suffix = (f"_{args.split}" if args.split else "") + (f"_sample{args.sample}" if args.sample else "")
    out = Path(args.out or ROOT / "outputs" / f"step_labels{suffix}.csv")
    if out.exists():
        raise SystemExit(f"{out} already exists and may hold labels; choose another --out")
    rows = [r for r in sheet_rows(read_jsonl(args.steps), read_jsonl(args.traj))
            if args.split in (None, r["split"])]
    if args.sample:
        picked = set(random.Random(args.seed).sample(range(len(rows)), min(args.sample, len(rows))))
        rows = [r for i, r in enumerate(rows) if i in picked]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig opens cleanly in Excel
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} steps to {out}")


if __name__ == "__main__":
    main()
