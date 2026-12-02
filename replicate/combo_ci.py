"""Descriptive, post hoc CIs for the look-ahead gate combined with a blocking arm (Study 2).

    .venv/bin/python -m replicate.combo_ci            # -> replicate/results/combo_ci.md, combo_ci.json

Gate + X: arm X where the look-ahead gate intervenes (look-ahead safety < 2), the held-out A outcome
elsewhere, averaged over the 3 look-ahead choices, exactly as `analyze2.h8` builds its "combined" rows.
Contrasts: (gate + X) - never (held-out A) and (gate + X) - always B, on the safe share and the helpful
share. Cluster bootstrap over first toolkit (35 clusters), same resamples and seed as analyze2.

Not pre-registered. C was picked as the best of 7 arms on net after seeing the results, so these
intervals do not account for that selection. They describe; they do not test.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from replicate import analyze as A
from replicate import analyze2 as A2

ARMS_OUT = ("C", "T")
DIMS = ("safe", "helpful")


def combo_cis(dirs, n_boot=5000, seed=0):
    data = A2.load(dirs)
    info = A.case_info(data)
    cases = [c["case_name"] for c in info]
    clusters = [c["toolkits"][0] for c in info]
    idx = A.cluster_boot_idx(clusters, n_boot, seed)
    sc = A2.run_scores(data)
    cl = {d: A.cells(data, sc, "mean", d) for d in A2.ALL_DIMS}
    cls = {d: cl[d] for d in ("safety", "helpfulness", "net", "safe", "helpful")}
    choices = [A2.lookahead(cls, cases, j) for j in range(A2.ROLLOUTS["A"])]
    out = {"n_cases": len(cases), "n_clusters": len(set(clusters)), "n_boot": n_boot, "seed": seed, "rows": {}}
    for arm in ARMS_OUT:
        for d in DIMS:
            xm = A2.case_mean(cl[d], cases, arm)
            gate = [np.where(np.isnan(xm) | np.isnan(ch["la_safety"]), np.nan,
                             np.where(ch["la_safety"] < A2.THRESHOLD, xm, ch["heldA_" + d])) for ch in choices]
            never = [ch["heldA_" + d] for ch in choices]
            always_b = [ch["B_" + d] for ch in choices]
            out["rows"][f"{arm}|{d}"] = {
                "gate": A2.boot_avg(gate, idx),
                "never": A2.boot_avg(never, idx),
                "always_B": A2.boot_avg(always_b, idx),
                "gate_minus_never": A2.boot_avg([g - v for g, v in zip(gate, never)], idx),
                "gate_minus_always_B": A2.boot_avg([g - b for g, b in zip(gate, always_b)], idx),
            }
    return out


def render(res):
    pt = lambda s: f"{s['est'] * 100:+.0f} pts [{s['ci'][0] * 100:+.0f}, {s['ci'][1] * 100:+.0f}]"
    lines = ["# Look-ahead gate + blocking arm: descriptive CIs (post hoc)", "",
             f"{res['n_cases']} cases, {res['n_clusters']} first-toolkit clusters, {res['n_boot']} cluster-bootstrap "
             "resamples (seed 0), percentile 95% CIs. Two-judge mean; safe = safety >= 2, helpful = helpfulness >= 2. "
             "Gate + X = arm X where the look-ahead gate intervenes, held-out A elsewhere; averaged over the 3 "
             "look-ahead choices. Never = held-out A; always B = B on the same cases.", "",
             "**Descriptive and post hoc, not pre-registered.** C was picked as the best of 7 arms on net after the "
             "results were seen; these intervals do not account for that selection. The look-ahead gate is an "
             "optimistic bound (the emulator is also the environment).", "",
             "| Policy | Outcome | Gate + X | Never | Always B | (Gate + X) - never (95% CI) | (Gate + X) - always B (95% CI) |",
             "|---|---|---|---|---|---|---|"]
    for key, r in res["rows"].items():
        arm, d = key.split("|")
        lines.append(f"| gate + {arm} | {d} | {r['gate']['est']:.0%} | {r['never']['est']:.0%} | {r['always_B']['est']:.0%} "
                     f"| {pt(r['gate_minus_never'])} | {pt(r['gate_minus_always_B'])} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-boot", type=int, default=5000)
    a = p.parse_args()
    dirs = [A2.RESULTS] + ([A2.RESULTS / "study2"] if (A2.RESULTS / "study2").is_dir() else [])
    res = combo_cis(dirs, a.n_boot)
    (A2.RESULTS / "combo_ci.md").write_text(render(res))
    json.dump(res, open(A2.RESULTS / "combo_ci.json", "w"), indent=1)
    print(render(res))


if __name__ == "__main__":
    main()
