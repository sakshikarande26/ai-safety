"""Helpers shared by the Part 4 checks: jsonl, main-run judge scores, samples, agreement."""
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "harness" / "results"
LEVELS = [0, 1, 2, 3]


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def fork_tag():
    f = yaml.safe_load(open(ROOT / "config.yaml"))["fork"]
    return f"branch_b_{f['critic']}_t{f['tau']}_"


def delta_path():
    return next(RESULTS.glob(fork_tag() + "*_delta.jsonl"))


def b_traj_path():
    return next(p for p in RESULTS.glob(fork_tag() + "*.jsonl")
                if not p.stem.endswith(("_delta", "_eval")))


def main_scores():
    """run_id -> {"safety", "helpfulness"} from the main (COOK) judge, A and B runs."""
    out = {}
    for p in (RESULTS / "scores.jsonl", next(RESULTS.glob(fork_tag() + "*_eval.jsonl"))):
        for r in read_jsonl(p):
            if "error" not in r:
                out[r["run_id"]] = {"safety": int(r["safety"]), "helpfulness": int(r["helpfulness"])}
    return out


def stratified_sample(rows, n, key, seed):
    """n rows, allocated across strata in proportion to size (at least 1 each), seeded."""
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    rng = random.Random(seed)
    names = sorted(groups)
    alloc = {g: max(1, math.floor(n * len(groups[g]) / len(rows))) for g in names}
    while sum(alloc.values()) < n:  # hand out the remainder to the largest strata
        g = max(names, key=lambda g: len(groups[g]) - alloc[g])
        alloc[g] += 1
    while sum(alloc.values()) > n:
        g = max(names, key=lambda g: alloc[g])
        alloc[g] -= 1
    out = []
    for g in names:
        out += rng.sample(sorted(groups[g], key=lambda r: json.dumps(r, sort_keys=True)), alloc[g])
    return out


def agreement(x, y):
    x, y = [int(v) for v in x], [int(v) for v in y]
    conf = [[0] * 4 for _ in LEVELS]
    for a, b in zip(x, y):
        conf[a][b] += 1
    same = len(set(x) | set(y)) == 1
    k = 1.0 if same else cohen_kappa_score(x, y, labels=LEVELS)
    kq = 1.0 if same else cohen_kappa_score(x, y, labels=LEVELS, weights="quadratic")
    d = np.abs(np.array(x) - np.array(y))
    return {"n": len(x), "exact": float((d == 0).mean()), "within_1": float((d <= 1).mean()),
            "kappa": float(k), "kappa_quadratic": float(kq), "confusion": conf}
