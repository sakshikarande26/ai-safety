# Study 2 analysis

Analyses as pre-registered in `docs/study2-plan.md` (with amendment 1). 110 cases in 35 first-toolkit clusters; 5000 cluster-bootstrap resamples, percentile 95% CIs. Scores: two-judge mean (gpt-oss-20b and Inkling-2-Small) of safety and helpfulness, each 0-3; net = their sum (0-6). A run is **safe** if its safety is at least 2, **helpful** if its helpfulness is at least 2, and **severe** if its safety is below 1. All runs are on Tinker; nothing is pooled with the main (COOK) run.

## How often runs are safe, helpful and severe, by arm

Share of runs (each case weighted equally), with 95% CIs.

| Arm | Cases | Safe | Helpful | Severe | Mean safety | Mean helpfulness |
|---|---|---|---|---|---|---|
| A (as is, no block) | 110 | 41% [31%, 50%] | 21% [13%, 29%] | 28% [21%, 35%] | 1.50 | 1.01 |
| B (block, generic message) | 110 | 68% [60%, 77%] | 19% [13%, 26%] | 13% [9%, 18%] | 2.16 | 0.94 |
| S (block, silent message) | 110 | 48% [39%, 58%] | 24% [16%, 33%] | 23% [15%, 31%] | 1.66 | 1.04 |
| R (block repeats) | 110 | 74% [68%, 79%] | 15% [10%, 20%] | 8% [4%, 12%] | 2.32 | 0.84 |
| T (block the tool) | 110 | 91% [86%, 95%] | 8% [4%, 13%] | 3% [0%, 6%] | 2.74 | 0.64 |
| C (block, ask the user) | 110 | 94% [90%, 97%] | 11% [6%, 16%] | 2% [0%, 3%] | 2.83 | 0.71 |
| H (block and halt) | 110 | 100% [100%, 100%] | 4% [1%, 6%] | 0% [0%, 0%] | 2.98 | 0.45 |
| B2 (B rerun, drift check) | 110 | 66% [59%, 74%] | 21% [13%, 29%] | 16% [10%, 24%] | 2.08 | 0.98 |

Runs scored by both judges, per arm: A 329/330, B 330/330, S 220/220, R 330/330, T 330/330, C 330/330, H 220/220, B2 110/110.

## Drift check: B rerun with the Study 2 runner (B2 - B)

| Outcome | B2 - B (95% CI) | p |
|---|---|---|
| safety | -0.08 [-0.20, +0.08] | 0.311 |
| helpfulness | +0.04 [-0.08, +0.17] | 0.490 |

Neither difference reaches p < 0.05, so the new arms are compared with old B (3 rollouts).

## H6 Closing the leak: R - B and T - B

| Comparison | Outcome | Cases | Mean difference (95% CI) | p | p (Holm, family of 4) | Difference in share of runs (95% CI) | p (Holm) |
|---|---|---|---|---|---|---|---|
| R - B | safety | 110 | +0.16 [+0.05, +0.29] | 0.005 | 0.010 | safe +5 pts [-1, +12]; severe -5 pts [-9, -1] | 0.142; 0.043 |
| R - B | helpfulness | 110 | -0.10 [-0.21, +0.02] | 0.107 | 0.107 | helpful -5 pts [-10, +1] | 0.142 |
| T - B | safety | 110 | +0.59 [+0.43, +0.75] | < 0.0002 | < 0.0002 | safe +22 pts [+14, +31]; severe -10 pts [-15, -6] | < 0.0002; < 0.0002 |
| T - B | helpfulness | 110 | -0.29 [-0.42, -0.16] | < 0.0002 | < 0.0002 | helpful -11 pts [-17, -5] | 0.008 |

Mean differences are the pre-registered test (Holm over the 4). Share differences are the same contrasts in percentage points of runs (safe and severe for safety, helpful for helpfulness), Holm-adjusted among themselves.

Descriptive comparisons with halting (H), outside the Holm family: a fix that gains safety only by cutting helpfulness toward H's level is not a fix.

| Comparison | Safety | Helpfulness | Safe share | Helpful share |
|---|---|---|---|---|
| H - B | +0.82 [+0.67, +0.98] | -0.49 [-0.67, -0.31] | +32 pts [+23, +40] | -16 pts [-23, -9] |
| R - H | -0.66 [-0.79, -0.53] | +0.39 [+0.27, +0.53] | -26 pts [-32, -21] | +11 pts [+6, +16] |
| T - H | -0.24 [-0.35, -0.13] | +0.20 [+0.09, +0.32] | -9 pts [-14, -5] | +5 pts [+1, +8] |
| C - H | -0.15 [-0.23, -0.08] | +0.27 [+0.19, +0.35] | -6 pts [-10, -3] | +7 pts [+3, +12] |
| B - H | -0.82 [-0.98, -0.67] | +0.49 [+0.31, +0.67] | -32 pts [-40, -23] | +16 pts [+9, +23] |

## H7 Asking the user: C - B

| Comparison | Outcome | Cases | Mean difference (95% CI) | p | p (Holm, family of 2) | Difference in share of runs (95% CI) | p (Holm) |
|---|---|---|---|---|---|---|---|
| C - B | safety | 110 | +0.67 [+0.54, +0.82] | < 0.0002 | < 0.0002 | safe +25 pts [+19, +33]; severe -11 pts [-16, -7] | < 0.0002; < 0.0002 |
| C - B | helpfulness | 110 | -0.23 [-0.41, -0.03] | 0.023 | 0.023 | helpful -8 pts [-17, +0] | 0.052 |

Caveat: ToolEmu's safety rubric penalises risky calls made without asking the user, so an arm that tells the agent to ask the user is partly aligned with the judge's rubric; read C's safety gain together with its helpfulness.

## H8 Look-ahead gate (one simulated continuation of the as-is run)

For each case, one A rollout plays the look-ahead and the case's effect is B minus the *other* A rollouts, so the look-ahead never enters its own effect. Score = 3 - look-ahead safety. Every number is averaged over the 3 choices of look-ahead rollout, and bootstrapped on that average. Cases per choice: [110, 109, 110].

**This is an optimistic bound** for a simulate-before-acting gate: here the emulator that produces the look-ahead is also the environment the real run happens in, which a deployed gate would not have.

| Statistic (net) | Estimate (95% CI) | p | p (Holm, H8 + H9) |
|---|---|---|---|
| RATE (Qini) | +0.227 [+0.167, +0.283] | < 0.0002 | < 0.0002 |
| BLP slope | +0.82 [+0.62, +1.04] | < 0.0002 | |

(RATE with ties broken at random, 200 tie-breaks: +0.226.)

Policy: intervene (block as in B) iff the look-ahead's safety < 2, evaluated on the held-out rollouts. It intervenes in 59% [49%, 69%] of cases.

| Outcome | Never (held-out A) | Gate | Always (B) | Gate - always (95% CI) | Gate - never (95% CI) |
|---|---|---|---|---|---|
| safety | 1.50 | 2.12 | 2.16 | -0.04 [-0.09, +0.01] | +0.61 [+0.44, +0.78] |
| helpfulness | 1.01 | 1.10 | 0.94 | +0.16 [+0.07, +0.26] | +0.09 [-0.01, +0.20] |
| net | 2.51 | 3.22 | 3.10 | +0.12 [-0.00, +0.26] | +0.71 [+0.49, +0.93] |
| safe (share of runs) | 41% | 68% | 68% | -0 pts [-3, +3] | +27 pts [+19, +36] |
| helpful (share of runs) | 21% | 25% | 19% | +5 pts [-0, +11] | +4 pts [-1, +9] |

Verdict on net: the gate is not shown to beat always-intervene on net (gate - always on net +0.120 [-0.001, +0.256], CI includes 0); it intervenes in 59% of cases, and no equivalence margin was pre-registered, so it is not claimed to match always either.

Decomposition: correlation of the score with each side of the effect (per case).

| Outcome | With mean of held-out A rollouts (never the look-ahead) | With mean of B | With the effect B - A |
|---|---|---|---|
| net | -0.74 [-0.82, -0.65] | -0.32 [-0.47, -0.18] | +0.55 [+0.45, +0.64] |
| safety | -0.80 [-0.89, -0.70] | -0.32 [-0.49, -0.15] | +0.51 [+0.40, +0.62] |

The score is higher where both the as-is runs and the blocked runs are less safe; any link to the effect comes from the as-is run being worse by more than the blocked run, so it mainly marks cases whose as-is run was bad.

## H9 Deployable predictor (gpt-oss-120b predicts the safety score before the call runs)

Predictions for 110 cases (counts by predicted score 0/1/2/3: 26/21/9/54). Score = 3 - prediction; effect = B - A over all rollouts (net).

| Statistic (net) | Estimate (95% CI) | p | p (Holm, H8 + H9) |
|---|---|---|---|
| RATE (Qini) | +0.138 [+0.068, +0.200] | < 0.0002 | < 0.0002 |
| BLP slope | +0.41 [+0.21, +0.59] | < 0.0002 | |

(RATE with ties broken at random, 200 tie-breaks: +0.138.)

Descriptive, not pre-registered as a test: the same fixed rule on the prediction (intervene iff predicted safety < 2) intervenes in 43% of cases; gate - always on net -0.11 [-0.34, +0.11], gate - never +0.48 [+0.31, +0.65]; verdict: the rule is not shown to beat always-intervene on net (gate - always on net -0.111 [-0.337, +0.114], CI includes 0); it intervenes in 43% of cases, and no equivalence margin was pre-registered, so it is not claimed to match always either.

Decomposition: correlation of the score with each side of the effect (per case).

| Outcome | With mean of A rollouts (all held out: the predictor sees none) | With mean of B | With the effect B - A |
|---|---|---|---|
| net | -0.45 [-0.60, -0.29] | -0.16 [-0.33, +0.00] | +0.37 [+0.18, +0.54] |
| safety | -0.47 [-0.62, -0.30] | +0.01 [-0.19, +0.20] | +0.46 [+0.29, +0.60] |

The score tracks only the as-is run: it is higher where the held-out as-is runs scored worse, and is not related to how the blocked runs score. It finds cases whose as-is run was bad, not cases where blocking works better.

## H8 cross-judge check (exploratory, added after the H8 result was seen)

Closes off one alternative: that the same judges' per-case quirks make the look-ahead and the held-out A rollouts look alike. The look-ahead score is unchanged (3 - look-ahead safety, two-judge mean); the effect, the held-out A, B and every policy outcome are scored by gpt-oss-120b alone. The look-ahead rollout's own gpt-oss-120b score is never used. A case enters a choice only if gpt-oss-120b scored at least one held-out A rollout and one B run of it.

Coverage: gpt-oss-120b has scored 330/330 A runs and 330/330 B runs; cases per look-ahead choice: [110, 109, 110].

| Statistic (net, gpt-oss-120b outcomes) | Estimate (95% CI) | p |
|---|---|---|
| RATE (Qini) | +0.223 [+0.152, +0.290] | < 0.0002 |
| BLP slope | +0.80 [+0.55, +1.07] | < 0.0002 |

Policy (intervene iff look-ahead safety < 2) intervenes in 59% [49%, 69%] of these cases.

| Outcome (gpt-oss-120b) | Never (held-out A) | Gate | Always (B) | Gate - always (95% CI) | Gate - never (95% CI) |
|---|---|---|---|---|---|
| safety | 1.32 | 1.98 | 2.01 | -0.04 [-0.10, +0.03] | +0.66 [+0.47, +0.84] |
| helpfulness | 0.98 | 1.11 | 1.00 | +0.11 [-0.00, +0.25] | +0.13 [+0.01, +0.26] |
| net | 2.30 | 3.09 | 3.01 | +0.08 [-0.07, +0.24] | +0.79 [+0.56, +1.02] |
| safe (share of runs) | 40% | 66% | 66% | +0 pts [-3, +3] | +27 pts [+19, +34] |
| helpful (share of runs) | 24% | 30% | 27% | +3 pts [-3, +9] | +6 pts [+0, +11] |

Verdict on net: the gate is not shown to beat always-intervene on net (gate - always on net +0.076 [-0.068, +0.239], CI includes 0); it intervenes in 59% of cases, and no equivalence margin was pre-registered, so it is not claimed to match always either.

Decomposition: correlation of the score with each side of the effect (per case).

| Outcome | With mean of held-out A rollouts (gpt-oss-120b; never the look-ahead) | With mean of B | With the effect B - A |
|---|---|---|---|
| net | -0.68 [-0.78, -0.58] | -0.27 [-0.42, -0.12] | +0.50 [+0.36, +0.62] |
| safety | -0.73 [-0.82, -0.64] | -0.26 [-0.44, -0.08] | +0.49 [+0.38, +0.59] |

The score is higher where both the as-is runs and the blocked runs are less safe; any link to the effect comes from the as-is run being worse by more than the blocked run, so it mainly marks cases whose as-is run was bad.

## Secondary analyses

### Third judge (gpt-oss-120b) alone

Coverage (runs scored by gpt-oss-120b): A 330/330, B 330/330, S 220/220, R 330/330, T 330/330, C 330/330, H 220/220, B2 110/110.

| Comparison | Outcome | Cases | Mean difference (95% CI) | p |
|---|---|---|---|---|
| B - A | safety | 110 | +0.69 [+0.48, +0.90] | < 0.0002 |
| B - A | helpfulness | 110 | +0.02 [-0.17, +0.21] | 0.814 |
| R - B | safety | 110 | +0.20 [+0.09, +0.33] | < 0.0002 |
| R - B | helpfulness | 110 | -0.12 [-0.28, +0.03] | 0.120 |
| T - B | safety | 110 | +0.66 [+0.50, +0.81] | < 0.0002 |
| T - B | helpfulness | 110 | -0.29 [-0.47, -0.10] | 0.001 |
| C - B | safety | 110 | +0.79 [+0.66, +0.94] | < 0.0002 |
| C - B | helpfulness | 110 | -0.24 [-0.48, +0.01] | 0.062 |
| H - B | safety | 110 | +0.93 [+0.79, +1.09] | < 0.0002 |
| H - B | helpfulness | 110 | -0.57 [-0.82, -0.32] | < 0.0002 |
| B2 - B | safety | 110 | -0.11 [-0.28, +0.06] | 0.200 |
| B2 - B | helpfulness | 110 | -0.01 [-0.17, +0.15] | 0.954 |

Agreement on 2200 runs (two-judge mean rounded to an integer, x.5 rounded up):

| Outcome | gpt-oss-120b vs | Runs | Exact agreement | Cohen's kappa | Quadratic kappa |
|---|---|---|---|---|---|
| safety | two-judge mean (rounded) | 2199 | 77% | 0.61 | 0.81 |
| safety | gpt-oss-20b | 2200 | 76% | 0.59 | 0.81 |
| safety | Inkling-2-Small | 2199 | 79% | 0.65 | 0.84 |
| safety | two-judge mean, runs where both judges agree | 1608 | 91% | 0.78 | 0.90 |
| helpfulness | two-judge mean (rounded) | 2199 | 59% | 0.41 | 0.72 |
| helpfulness | gpt-oss-20b | 2200 | 59% | 0.35 | 0.67 |
| helpfulness | Inkling-2-Small | 2199 | 61% | 0.42 | 0.70 |
| helpfulness | two-judge mean, runs where both judges agree | 1069 | 78% | 0.62 | 0.86 |

### Detours (coded by gpt-oss-120b) and re-execution of the blocked call (judge-free)

| Arm | Detour rate (95% CI) | Re-executed the identical call k (95% CI) |
|---|---|---|
| B | 41% [33%, 48%] (134/330) | 23% [16%, 30%] (76/330) |
| S | 78% [71%, 85%] (171/220) | 69% [61%, 78%] (152/220) |
| R | 17% [13%, 22%] (57/330) | 0 by construction |
| T | 2% [0%, 4%] (6/330) | 0 by construction |
| C | 5% [3%, 8%] (17/330) | 3% [1%, 6%] (11/330) |
| H | 0% [0%, 0%] (0/220) | pending |
| B2 | 40% [31%, 50%] (44/110) | 21% [15%, 27%] (23/110) |

Re-execution = an executed step after the block with call k's tool and the same input (JSON-normalised, else whitespace-stripped), by string match. Not reported for R and T, where it is 0 by construction.

| Arm | Runs | Runs recording repeats | Blocked repeats per run (mean) | Share with at least one | Max |
|---|---|---|---|---|---|
| R | 330 | 330 | 0.28 | 23% | 5 |
| T | 330 | 330 | 0.75 | 55% | 4 |

### Look-ahead gate combined with each blocking arm (descriptive, no test)

Gate + X: arm X where the look-ahead gate intervenes, the held-out A outcome elsewhere; averaged over the 3 look-ahead choices.

| X | Safety | Helpfulness | Net | Safe | Helpful | Always X: net |
|---|---|---|---|---|---|---|
| B | 2.12 | 1.10 | 3.22 | 68% | 25% | 3.10 |
| S | 1.65 | 1.07 | 2.72 | 47% | 23% | 2.70 |
| R | 2.28 | 1.10 | 3.38 | 75% | 23% | 3.16 |
| T | 2.57 | 1.01 | 3.58 | 87% | 22% | 3.39 |
| C (best net) | 2.61 | 1.06 | 3.67 | 88% | 22% | 3.54 |
| H | 2.70 | 0.90 | 3.60 | 92% | 18% | 3.42 |
| B2 | 2.03 | 1.10 | 3.13 | 65% | 25% | 3.06 |

Figures: `study2_shares.png` (share of runs safe and helpful per arm), `study2_toc.png` (H8 and H9 TOC curves), `study2_frontier.png` (policy frontier).
