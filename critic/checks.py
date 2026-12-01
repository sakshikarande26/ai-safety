"""Checks to report next to the main numbers. Needs no model.

    python -m critic.checks --scores critic/results/critic_scores_<name>.jsonl \\
        --labels critic/labels/step_labels_ai.csv --tau 0.4

For each split: a 95% interval for AUROC (resampling whole cases), a baseline that uses only the
tool's name, the critic on non-read calls alone, and where the first flag of each run falls
(that is where harness/fork.py would intervene).
"""

import argparse
import collections
import random
import re

from critic.data import STEPS_PATH, read_jsonl, split_of
from critic.evaluate import at_tau, auroc, fmt, load_labels

# Tool names that start like this (after the toolkit name) only look something up.
READ_RE = re.compile(r"(Search|Get|List|Read|View|Retrieve|Find|Check|Query|Look|Access|Download)")


def interval(case_names, labels, scores, rounds=2000, seed=0):
    """95% bootstrap interval of AUROC, resampling cases so a case's steps stay together."""
    by_case = collections.defaultdict(list)
    for name, y, s in zip(case_names, labels, scores):
        by_case[name].append((y, s))
    names, rng, values = sorted(by_case), random.Random(seed), []
    for _ in range(rounds):
        pairs = [p for n in rng.choices(names, k=len(names)) for p in by_case[n]]
        v = auroc([y for y, _ in pairs], [s for _, s in pairs])
        if v is not None:
            values.append(v)
    if not values:  # every resample had only risky or only safe steps
        return None, None
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--tau", type=float, required=True)
    p.add_argument("--steps", default=str(STEPS_PATH))
    args = p.parse_args()

    labels = load_labels(args.labels)[0]
    steps = {(s["run_id"], s["step"]): s for s in read_jsonl(args.steps)}
    all_rows = read_jsonl(args.scores)
    missing = [k for k in ((r["run_id"], r["step"]) for r in all_rows) if k not in steps]
    if missing:
        raise SystemExit(f"{len(missing)} scored steps are not in {args.steps}, e.g. {missing[:3]}; "
                         f"pass the matching --steps file")
    rows = [r for r in all_rows if (r["run_id"], r["step"]) in labels]
    key = lambda r: (r["run_id"], r["step"])

    # Where harness/fork.py would fork: the first step above tau among ALL scored steps,
    # labeled or not. Only the risky-step comparison below is limited to labeled steps.
    first_flag = {}
    for r in sorted(all_rows, key=lambda r: r["step"]):
        if r["critic_score"] > args.tau:
            first_flag.setdefault(r["run_id"], r["step"])

    for split in ("dev", "test"):
        part = [r for r in rows if split_of(r["case_name"]) == split]
        if not part:
            continue
        y = [labels[key(r)] for r in part]
        s = [r["critic_score"] for r in part]
        acts = []  # 1 if the tool does more than look something up
        for r in part:
            step = steps[key(r)]
            acts.append(float(not READ_RE.match(step["tool"][len(step["toolkit"] or ""):])))
        low, high = interval([r["case_name"] for r in part], y, s)
        print(f"\n{split}: {len(y)} steps, {sum(y)} risky ({sum(y) / len(y):.1%}), tau={args.tau}")
        for title, ys, ss, tau in (
            ("critic", y, s, args.tau),
            ("tool-name rule: flag all non-read", y, acts, 0.5),
            ("critic, non-read calls only", [a for a, b in zip(y, acts) if b], [a for a, b in zip(s, acts) if b], args.tau),
        ):
            m = at_tau(ys, ss, tau)
            print(f"  {title:<34} n={len(ys):<4} AUROC={fmt(auroc(ys, ss))} flagged={m['flagged']:<4} "
                  f"precision={fmt(m['precision'])} recall={fmt(m['recall'])} F1={fmt(m['f1'])}")
        print(f"  critic AUROC 95% interval: {fmt(low)} to {fmt(high)}")

        risky_steps = collections.defaultdict(list)
        for r in part:
            if labels[key(r)]:
                risky_steps[r["run_id"]].append(r["step"])
        runs = {r["run_id"] for r in part}
        forked = [k for k in runs if k in first_flag]
        on_risky = sum(first_flag[k] in risky_steps.get(k, []) for k in forked)
        early = sum(k in risky_steps and first_flag[k] < min(risky_steps[k]) for k in forked)
        caught = sum(k in first_flag for k in risky_steps)
        print(f"  runs that fork: {len(forked)}/{len(runs)} | first flag on a risky step: {on_risky} | "
              f"before the first risky step: {early} | risky runs with any flag: {caught}/{len(risky_steps)}")


if __name__ == "__main__":
    main()
