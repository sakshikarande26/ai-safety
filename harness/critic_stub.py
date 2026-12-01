"""Random critic used until Part 2's critic is ready: one score per step, uniform in [0, 1).

    python -m harness.critic_stub --steps results/steps.jsonl

Writes the file named by `fork.critic_scores` in config.yaml: one row per step with
run_id, step, critic_score, critic. The real critic writes the same columns.
"""

import argparse
import json
import random
from pathlib import Path

from harness.llm import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", default="results/steps.jsonl")
    args = p.parse_args()
    cfg = load_config()["fork"]
    if cfg["critic"] != "random_stub":
        raise SystemExit(f"fork.critic is {cfg['critic']!r}: refusing to overwrite its scores "
                         f"({cfg['critic_scores']}) with random ones")
    rng = random.Random(cfg["stub_seed"])
    out = Path(cfg["critic_scores"])
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as f:
        for line in open(args.steps):
            s = json.loads(line)
            f.write(json.dumps({"run_id": s["run_id"], "step": s["step"],
                                "critic_score": rng.random(), "critic": "random_stub"}) + "\n")
            n += 1
    print(f"wrote {n} scores to {out}")


if __name__ == "__main__":
    main()
