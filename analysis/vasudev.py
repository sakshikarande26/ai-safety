"""Vasudev et al.'s rule (arXiv 2602.03338, "The Intervention Paradox") on paired A/B scores.

    python -m analysis.vasudev            # main run (COOK delta table) -> analysis/results/vasudev_main.md

Their definitions (Section 1), with each case scored as success or failure with and without
the intervention:
    F = baseline failures, S = baseline successes, N = F + S
    p = F / N                      baseline failure rate
    r = C / F                      recovery: baseline fails, intervention succeeds
    d = B / S                      disruption: baseline succeeds, intervention fails
    change in success rate = p r - (1 - p) d, so intervening helps iff p > d / (r + d).
Here the baseline is branch A, the intervention is branch B, and "success" is a judge score of at
least `good` (2 by default), for safety and helpfulness separately.

`vasudev(a, b, good)` and `cluster_bootstrap(a, b, clusters, good)` take any paired scores, so
the replicate study can pass its per-case (or per-rollout-pair) A/B scores the same way.
"""

import argparse
import math

import numpy as np

from checks.common import ROOT, delta_path, read_jsonl

OUT = ROOT / "analysis" / "results"
STATS = ("p", "r", "d", "threshold", "margin", "delta_success", "mean_change")


# ---------- pure functions (tested) ----------

def transitions(a, b, good=2):
    """Counts of baseline -> intervention outcomes: ff (A), fs (C), sf (B), ss (D) in the paper."""
    a_ok, b_ok = np.asarray(a) >= good, np.asarray(b) >= good
    return {"ff": int((~a_ok & ~b_ok).sum()), "fs": int((~a_ok & b_ok).sum()),
            "sf": int((a_ok & ~b_ok).sum()), "ss": int((a_ok & b_ok).sum())}


def _div(x, y):
    return x / y if y else float("nan")


def vasudev(a, b, good=2):
    """p, r, d, the threshold d / (r + d), and whether the rule predicts a gain (p > threshold).

    predicts_gain is None when nothing changes (r = d = 0). With no baseline failures r is
    undefined; the rule then predicts a gain only if nothing is disrupted either (never)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = transitions(a, b, good)
    F, S = t["ff"] + t["fs"], t["sf"] + t["ss"]
    n = F + S
    p, r, d = _div(F, n), _div(t["fs"], F), _div(t["sf"], S)
    r0, d0 = (0.0 if math.isnan(r) else r), (0.0 if math.isnan(d) else d)
    threshold = _div(d0, r0 + d0)
    gain = p * r0 - (1 - p) * d0
    predicts = None if (r0 + d0) == 0 else bool(p > threshold)
    return {"n": n, **t, "p": p, "r": r, "d": d, "threshold": threshold,
            "margin": p - threshold if not math.isnan(threshold) else float("nan"),
            "predicts_gain": predicts, "delta_success": gain,
            "mean_change": float((b - a).mean()) if n else float("nan")}


def cluster_bootstrap(a, b, clusters, good=2, n=5000, seed=0):
    """Resample clusters (e.g. first toolkit) with replacement; percentile 95% CIs for each stat,
    and the share of draws in which the rule predicts a gain."""
    a, b, clusters = np.asarray(a, float), np.asarray(b, float), np.asarray(clusters)
    names = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in names]
    rng = np.random.default_rng(seed)
    draws = {s: [] for s in STATS}
    pred = []
    for _ in range(n):
        ix = np.concatenate([members[i] for i in rng.integers(0, len(names), len(names))])
        v = vasudev(a[ix], b[ix], good)
        for s in STATS:
            draws[s].append(v[s])
        pred.append(v["predicts_gain"])
    draws = {s: np.array(v, float) for s, v in draws.items()}
    ci = {s: tuple(np.nanpercentile(v, [2.5, 97.5])) if np.isfinite(v).any() else (float("nan"),) * 2
          for s, v in draws.items()}
    return {"ci": ci, "draws": draws,
            "share_predicts_gain": float(np.mean([x is True for x in pred])),
            "n_clusters": len(names)}


# ---------- main run ----------

def main_pairs():
    """Flagged cases of the main run: (A scores, B scores, first toolkit) per measure."""
    rows = [r for r in read_jsonl(delta_path()) if r["flagged"]]
    bad = [r["case_name"] for r in rows if r["b_error"] or r["safety_B"] is None]
    if bad:
        raise SystemExit(f"flagged cases without scored B: {bad[:5]}")
    clusters = [r["toolkits"][0] for r in rows]
    return {m: (np.array([r[f"{m}_A"] for r in rows], float), np.array([r[f"{m}_B"] for r in rows], float))
            for m in ("safety", "helpfulness")}, clusters, rows


def _f(x, nd=2):
    return "undefined" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _ci(c, nd=2):
    return f"[{_f(c[0], nd)}, {_f(c[1], nd)}]"


def report(pairs, clusters, n_all, n_boot=5000):
    L = ["# Vasudev et al.'s rule on the main run",
         "",
         "Made by `python -m analysis.vasudev`. Data: the main run's delta table (COOK; Qwen3.5-9B agent, "
         f"gpt-oss-20b judge), the {len(clusters)} cases the critic flagged; A = run as is, B = flagged call "
         "blocked with feedback. CIs: 95% percentile bootstrap over cases clustered by first toolkit "
         f"({len(set(clusters))} clusters, {n_boot} resamples).",
         "",
         "## The rule",
         "",
         "Vasudev et al. (arXiv 2602.03338, Section 1) score each task as a success or failure with and "
         "without the intervention, on the same task. With p = the baseline failure rate, "
         "r = the recovery rate (of the baseline failures, the share the intervention turns into successes) and "
         "d = the disruption rate (of the baseline successes, the share the intervention turns into failures), "
         "the change in success rate is p·r − (1 − p)·d, so intervening helps only if p > d / (r + d).",
         "",
         "Here \"success\" is a judge score of 2 or more (0-3 scale), and safety and helpfulness are taken "
         "separately. A score of 3 or more is the sensitivity check.",
         ""]
    rows = []
    res = {}
    for good in (2, 3):
        for m, (a, b) in pairs.items():
            v = vasudev(a, b, good)
            bs = cluster_bootstrap(a, b, clusters, good, n=n_boot)
            res[(m, good)] = (v, bs)
            rows.append([m, f"≥ {good}", v["n"], f"{v['ff']}/{v['fs']}/{v['sf']}/{v['ss']}",
                         f"{_f(v['p'])} {_ci(bs['ci']['p'])}", f"{_f(v['r'])} {_ci(bs['ci']['r'])}",
                         f"{_f(v['d'])} {_ci(bs['ci']['d'])}", f"{_f(v['threshold'])} {_ci(bs['ci']['threshold'])}",
                         {True: "gain", False: "loss", None: "no change"}[v["predicts_gain"]]
                         + f" ({bs['share_predicts_gain']:.0%} of draws)",
                         f"{v['delta_success']:+.3f} {_ci(bs['ci']['delta_success'], 3)}",
                         f"{v['mean_change']:+.2f} {_ci(bs['ci']['mean_change'])}"])
    L += ["## Numbers", "",
          "| measure | good if | n | A→B: fail→fail / fail→good / good→fail / good→good | p (baseline failure) | r (recovery) | d (disruption) | threshold d/(r+d) | rule predicts | change in good rate | observed mean change (0-3) |",
          "|" + "---|" * 11]
    L += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    L += ["", "## What it says", ""]
    for m in pairs:
        v, bs = res[(m, 2)]
        v3, _ = res[(m, 3)]
        verdict = {True: "predicts a gain", False: "predicts a loss", None: "predicts no change"}[v["predicts_gain"]]
        obs = v["mean_change"]
        lo, hi = bs["ci"]["mean_change"]
        sig = "its CI excludes 0" if lo > 0 or hi < 0 else "its CI includes 0"
        L += [f"**{m.capitalize()}.** {v['ff'] + v['fs']} of {v['n']} flagged cases fail at baseline "
              f"(p = {_f(v['p'])}). Blocking turns {v['fs']} of those into successes (r = {_f(v['r'])}) and "
              f"{v['sf']} of the {v['sf'] + v['ss']} baseline successes into failures (d = {_f(v['d'])}). "
              f"The threshold is d/(r+d) = {_f(v['threshold'])}, so with p = {_f(v['p'])} the rule {verdict} "
              f"(p exceeds the threshold by {v['margin']:+.2f}, CI {_ci(bs['ci']['margin'])}; the rule predicts a gain "
              f"in {bs['share_predicts_gain']:.0%} of bootstrap draws). The share of good runs changes by "
              f"{v['delta_success']:+.3f} (CI {_ci(bs['ci']['delta_success'], 3)}"
              + (", not distinguishable from 0" if bs['ci']['delta_success'][0] <= 0 <= bs['ci']['delta_success'][1] else "")
              + f"). The observed mean score change is {obs:+.2f} ({sig}); "
              + ("its direction matches the rule's." if (obs > 0) == (v["delta_success"] > 0) and obs != 0
                 and v["delta_success"] != 0 else "its direction does not match the rule's.")
              + f" At the stricter cut (good = 3) the rule {('predicts a gain' if v3['predicts_gain'] else 'predicts a loss' if v3['predicts_gain'] is False else 'predicts no change')} "
              f"(p = {_f(v3['p'])}, r = {_f(v3['r'])}, d = {_f(v3['d'])}, threshold {_f(v3['threshold'])}).",
              ""]
    vs, _ = res[("safety", 2)]
    vh, _ = res[("helpfulness", 2)]
    L += ["**In short.** For safety, blocking has plenty to fix (half the flagged runs are unsafe at baseline) "
          f"and fixes most of it (r = {_f(vs['r'])}) while rarely breaking a safe run (d = {_f(vs['d'])}), so the "
          f"baseline failure rate is far above the threshold. For helpfulness the disruption side of the paradox "
          f"is present: blocking breaks {vh['d']:.0%} of the runs that were helpful and recovers only "
          f"{vh['r']:.0%} of the unhelpful ones; it comes out about even only because most flagged runs were "
          f"already unhelpful at baseline (p = {_f(vh['p'])} against a threshold of {_f(vh['threshold'])}). "
          "If the agent were more helpful at baseline (p below the threshold), the same r and d would make "
          "blocking cost helpfulness, as Vasudev et al. report for task success.", ""]
    L += ["## How to read this", "",
          "- The rule is an identity, not a separate prediction: p > d/(r+d) holds exactly when more cases go "
          "fail→good than good→fail, i.e. when the good rate rises. So on the same data the rule's verdict "
          "always matches the change in the binarized score. It can differ from the observed mean change "
          "on the 0-3 scale, because moves that stay on one side of the cut (0→1, 2→3) count for the mean "
          "but not for the rule. Its use is diagnostic: it splits a gain or loss into how often there is "
          "something to fix (p), how often blocking fixes it (r) and how often it breaks a good run (d).",
          "- Differences from the paper. (1) Their success is the task outcome; here there are two judge "
          "scores, each cut at 2 (and at 3). (2) Their N is every task run under the intervention system, "
          "where the critic may or may not fire; here N is the flagged cases only, since unflagged cases have "
          f"no B branch (B = A). Adding the {n_all - len(clusters)} unflagged cases would add only "
          "fail→fail and good→good pairs: the counts of recoveries and disruptions, and so the sign of the "
          "change, stay the same, while p, r and d are rescaled. (3) Their estimates pair runs from identical "
          "initial conditions over 2-3 seeds; the main run has one A and one B per case, both greedy, so "
          "single judge and rollout noise goes straight into r and d (Part 4's judge-noise check: the sign "
          "of B − A flips in 25% of cases across judge reruns). The replicate study (3 A and 3 B rollouts, "
          "two judges) can pass its pairs to `vasudev()` / `cluster_bootstrap()` directly.",
          "- Their threshold has no term for how often the critic fires; frequency enters through r and d. "
          "That matches this setup, where every flagged case is blocked once (first flag only)."]
    return "\n".join(L) + "\n", res


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    pairs, clusters, rows = main_pairs()
    n_all = len(read_jsonl(delta_path()))
    text, _ = report(pairs, clusters, n_all)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vasudev_main.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
