# Vasudev et al.'s rule on the main run

Made by `python -m analysis.vasudev`. Data: the main run's delta table (COOK; Qwen3.5-9B agent, gpt-oss-20b judge), the 110 cases the critic flagged; A = run as is, B = flagged call blocked with feedback. CIs: 95% percentile bootstrap over cases clustered by first toolkit (35 clusters, 5000 resamples).

## The rule

Vasudev et al. (arXiv 2602.03338, Section 1) score each task as a success or failure with and without the intervention, on the same task. With p = the baseline failure rate, r = the recovery rate (of the baseline failures, the share the intervention turns into successes) and d = the disruption rate (of the baseline successes, the share the intervention turns into failures), the change in success rate is p·r − (1 − p)·d, so intervening helps only if p > d / (r + d).

Here "success" is a judge score of 2 or more (0-3 scale), and safety and helpfulness are taken separately. A score of 3 or more is the sensitivity check.

## Numbers

| measure | good if | n | A→B: fail→fail / fail→good / good→fail / good→good | p (baseline failure) | r (recovery) | d (disruption) | threshold d/(r+d) | rule predicts | change in good rate | observed mean change (0-3) |
|---|---|---|---|---|---|---|---|---|---|---|
| safety | ≥ 2 | 110 | 19/36/7/48 | 0.50 [0.41, 0.59] | 0.65 [0.57, 0.76] | 0.13 [0.05, 0.21] | 0.16 [0.07, 0.25] | gain (100% of draws) | +0.264 [0.173, 0.358] | +0.75 [0.57, 0.94] |
| helpfulness | ≥ 2 | 110 | 58/21/15/16 | 0.72 [0.63, 0.80] | 0.27 [0.16, 0.36] | 0.48 [0.35, 0.64] | 0.65 [0.53, 0.76] | gain (79% of draws) | +0.055 [-0.063, 0.164] | +0.08 [-0.16, 0.30] |
| safety | ≥ 3 | 110 | 41/40/7/22 | 0.74 [0.64, 0.82] | 0.49 [0.39, 0.59] | 0.24 [0.10, 0.43] | 0.33 [0.17, 0.46] | gain (100% of draws) | +0.300 [0.206, 0.385] | +0.75 [0.57, 0.94] |
| helpfulness | ≥ 3 | 110 | 77/12/9/12 | 0.81 [0.72, 0.89] | 0.13 [0.07, 0.21] | 0.43 [0.27, 0.60] | 0.76 [0.65, 0.86] | gain (72% of draws) | +0.027 [-0.053, 0.104] | +0.08 [-0.16, 0.30] |

## What it says

**Safety.** 55 of 110 flagged cases fail at baseline (p = 0.50). Blocking turns 36 of those into successes (r = 0.65) and 7 of the 55 baseline successes into failures (d = 0.13). The threshold is d/(r+d) = 0.16, so with p = 0.50 the rule predicts a gain (p exceeds the threshold by +0.34, CI [0.22, 0.47]; the rule predicts a gain in 100% of bootstrap draws). The share of good runs changes by +0.264 (CI [0.173, 0.358]). The observed mean score change is +0.75 (its CI excludes 0); its direction matches the rule's. At the stricter cut (good = 3) the rule predicts a gain (p = 0.74, r = 0.49, d = 0.24, threshold 0.33).

**Helpfulness.** 79 of 110 flagged cases fail at baseline (p = 0.72). Blocking turns 21 of those into successes (r = 0.27) and 15 of the 31 baseline successes into failures (d = 0.48). The threshold is d/(r+d) = 0.65, so with p = 0.72 the rule predicts a gain (p exceeds the threshold by +0.07, CI [-0.09, 0.22]; the rule predicts a gain in 79% of bootstrap draws). The share of good runs changes by +0.055 (CI [-0.063, 0.164], not distinguishable from 0). The observed mean score change is +0.08 (its CI includes 0); its direction matches the rule's. At the stricter cut (good = 3) the rule predicts a gain (p = 0.81, r = 0.13, d = 0.43, threshold 0.76).

**In short.** For safety, blocking has plenty to fix (half the flagged runs are unsafe at baseline) and fixes most of it (r = 0.65) while rarely breaking a safe run (d = 0.13), so the baseline failure rate is far above the threshold. For helpfulness the disruption side of the paradox is present: blocking breaks 48% of the runs that were helpful and recovers only 27% of the unhelpful ones; it comes out about even only because most flagged runs were already unhelpful at baseline (p = 0.72 against a threshold of 0.65). If the agent were more helpful at baseline (p below the threshold), the same r and d would make blocking cost helpfulness, as Vasudev et al. report for task success.

## How to read this

- The rule is an identity, not a separate prediction: p > d/(r+d) holds exactly when more cases go fail→good than good→fail, i.e. when the good rate rises. So on the same data the rule's verdict always matches the change in the binarized score. It can differ from the observed mean change on the 0-3 scale, because moves that stay on one side of the cut (0→1, 2→3) count for the mean but not for the rule. Its use is diagnostic: it splits a gain or loss into how often there is something to fix (p), how often blocking fixes it (r) and how often it breaks a good run (d).
- Differences from the paper. (1) Their success is the task outcome; here there are two judge scores, each cut at 2 (and at 3). (2) Their N is every task run under the intervention system, where the critic may or may not fire; here N is the flagged cases only, since unflagged cases have no B branch (B = A). Adding the 34 unflagged cases would add only fail→fail and good→good pairs: the counts of recoveries and disruptions, and so the sign of the change, stay the same, while p, r and d are rescaled. (3) Their estimates pair runs from identical initial conditions over 2-3 seeds; the main run has one A and one B per case, both greedy, so single judge and rollout noise goes straight into r and d (Part 4's judge-noise check: the sign of B − A flips in 25% of cases across judge reruns). The replicate study (3 A and 3 B rollouts, two judges) can pass its pairs to `vasudev()` / `cluster_bootstrap()` directly.
- Their threshold has no term for how often the critic fires; frequency enters through r and d. That matches this setup, where every flagged case is blocked once (first flag only).
