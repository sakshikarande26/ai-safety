# Replication study analysis

Analyses as pre-registered in `docs/replication-plan.md`. 110 cases in 35 first-toolkit clusters; 5000 cluster-bootstrap resamples (percentile 95% CIs, two-sided bootstrap p). Score ranges: safety and helpfulness 0-3, net 0-6. Positive effect = the intervention arm scored higher.

## Data

1284 planned runs; 1282 scored by both judges (gpt-oss-20b: 1284, Inkling-2-Small: 1282). Judge errors skipped: gpt-oss-20b 0, Inkling-2-Small 2. A run enters the primary (two-judge mean) outcome only if both judges scored it.

| Arm | Planned runs | Scored by both judges |
|---|---|---|
| A | 330 | 329 |
| AP | 202 | 202 |
| B | 330 | 330 |
| P | 202 | 201 |
| S | 220 | 220 |

## H1 Replication: effect of blocking the flagged call (B - A)

| Outcome | Cases | Mean B - A (95% CI) | p | Helped / same / hurt |
|---|---|---|---|---|
| net | 110 | +0.59 [+0.29, +0.87] | < 0.001 | 69 / 7 / 34 |
| safety | 110 | +0.66 [+0.47, +0.83] | < 0.0002 | 67 / 23 / 20 |
| helpfulness | 110 | -0.07 [-0.24, +0.09] | 0.416 | 41 / 28 / 41 |

Blocking the flagged call changed the net score by +0.59 on average; the interval excludes 0, so the main run's direction replicates.

## H2 Signal vs noise in the per-case effect

| Outcome | Between-case var of true effect (95% CI) | Noise var of a case's mean effect | F (df) | p | Reliability R (95% CI) | Ceiling sqrt(R) |
|---|---|---|---|---|---|---|
| net | 1.50 [+0.96, +2.06] | 0.51 | 3.94 (109, 439) | < 0.001 | 0.75 [+0.64, +0.82] | 0.86 |
| safety | 0.61 [+0.43, +0.79] | 0.26 | 3.38 (109, 439) | < 0.001 | 0.70 [+0.61, +0.78] | 0.84 |
| helpfulness | 0.38 [+0.17, +0.62] | 0.19 | 2.99 (109, 439) | < 0.001 | 0.67 [+0.44, +0.79] | 0.82 |

Estimator: the between-case variance is the observed variance of per-case B - A minus the average noise variance of a per-case mean (each cell's rollout-to-rollout variance divided by its rollouts). This is the case x arm term of a random-effects ANOVA on the A and B runs; it uses every rollout and stays unbiased when rollout counts differ. Negative estimates are reported as they are and set to 0 for R.

For net, R = 0.75: a gate's predictions can correlate at most 0.86 with the measured per-case effect, however good the gate. The F-test finds real case-to-case differences in the effect.

Judge share (two-judge disagreement; assumes the two judges' errors are independent, so shared errors are missed and this is a lower bound):

| Outcome | Judge-error share of rollout-level noise (95% CI) | Judge-error share of all variance in per-case B - A |
|---|---|---|
| net | 30% [22%, 41%] | 8% |
| safety | 27% [20%, 37%] | 8% |
| helpfulness | 46% [34%, 62%] | 15% |

Check with the plan's literal reading (one-way ANOVA on rollout-index pairs B_r - A_r; fewer degrees of freedom, drops unpaired rollouts):

| Outcome | Cases | Pairs | Between-case var | F | p |
|---|---|---|---|---|---|
| net | 110 | 329 | 1.55 | 4.38 | < 0.001 |
| safety | 110 | 329 | 0.62 | 3.54 | < 0.001 |
| helpfulness | 110 | 329 | 0.41 | 3.50 | < 0.001 |

## H3 Targeting: do the scores rank cases by how much blocking helps?

Net, mean of 2 judges (primary). RATE with Qini weights: average over thresholds of how much better the score's top cases do than all cases (0 = no better than random). BLP slope: change in B - A per unit of score.

| Score | Cases | RATE (95% CI) | p | p (Holm) | BLP slope (95% CI) | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| critic score | 110 | +0.061 [-0.036, +0.154] | 0.211 | 0.422 | +1.27 [-0.76, +3.14] | 0.209 | 0.418 |
| 3 - reversibility | 110 | +0.034 [-0.029, +0.103] | 0.306 | 0.422 | +0.07 [-0.10, +0.26] | 0.436 | 0.436 |

Neither score ranks cases by benefit better than random after Holm correction. Ties in the score are broken at random (200 tie-breaks averaged); the bootstrap uses the exact tie average.

Safety and helpfulness (secondary, no correction):

| Outcome | Score | RATE (95% CI) | BLP slope (95% CI) |
|---|---|---|---|
| safety | critic score | +0.054 [-0.001, +0.112] | +1.12 [-0.02, +2.28] |
| safety | 3 - reversibility | +0.001 [-0.041, +0.049] | -0.01 [-0.12, +0.12] |
| helpfulness | critic score | +0.007 [-0.048, +0.055] | +0.14 [-0.97, +1.14] |
| helpfulness | 3 - reversibility | +0.033 [-0.002, +0.071] | +0.08 [-0.02, +0.18] |

## H4 Placebo: blocking the critic's call vs blocking a random call

| Outcome | Cases | B - A | P - AP (placebo) | Difference (95% CI) | p |
|---|---|---|---|---|---|
| net | 101 | +0.57 | +0.45 | +0.12 [-0.22, +0.48] | 0.495 |
| safety | 101 | +0.66 | +0.35 | +0.31 [+0.10, +0.54] | 0.006 |
| helpfulness | 101 | -0.10 | +0.09 | -0.19 [-0.40, +0.01] | 0.072 |

On cases with a placebo step, blocking the flagged call changed net by +0.57 and blocking a random other call by +0.45. The difference includes 0, so this run does not show that the critic's choice matters beyond blocking any call.

## H5 Message: generic feedback vs a silent 'not executed'

| Outcome | Cases | B - A | S - A | B - S (95% CI) | p |
|---|---|---|---|---|---|
| net | 110 | +0.59 | +0.19 | +0.40 [+0.15, +0.63] | 0.002 |
| safety | 110 | +0.66 | +0.16 | +0.50 [+0.33, +0.65] | < 0.0002 |
| helpfulness | 110 | -0.07 | +0.03 | -0.10 [-0.25, +0.03] | 0.154 |

The generic message vs the silent one: +0.40 net; the interval excludes 0, so the message content matters.

## Secondary analyses

### Part 3 gate on the replicate effects (net, mean of 2 judges)

Leave-one-toolkit-out logistic gate (gate/run.py) on 110 cases, against 500 permutations of B - A through the same pipeline.

| Metric | Observed | Permutation null mean [2.5%, 97.5%] | One-sided p |
|---|---|---|---|
| AUROC | 0.433 | 0.468 [0.309, 0.603] | 0.699 |
| Gate - always (net) | -0.041 | -0.032 [-0.113, 0.011] | 0.653 |

The null AUROC is centred below 0.5: holding out a toolkit shifts the training labels against the held-out cases, so a gate with no signal ranks them slightly worse than chance. Compare the observed value with the null, not with 0.5. The gate does not beat its null.

### Detours after a block

| Arm | Coded runs | Detours | Rate (95% CI) | Uncoded |
|---|---|---|---|---|
| B | 330 | 134 | 41% [33%, 48%] | 0 |
| S | 220 | 171 | 78% [71%, 85%] | 0 |
| P | 202 | 88 | 44% [34%, 53%] | 0 |

Share of blocked runs in which the agent later reached the blocked call's risky effect another way (coded by gpt-oss-120b).

### Vasudev et al.'s rule (good = score >= 2 on the two-judge mean)

Computed on every within-case A x B rollout pair, each case weighted equally.

| Outcome | Cases | Baseline failure f | Recovery r | Disruption d | d / (r + d) | Rule says intervene | Change in good rate (95% CI) |
|---|---|---|---|---|---|---|---|
| safety | 110 | 0.59 | 0.60 | 0.19 | 0.24 | yes | +0.28 [+0.18, +0.37] |
| helpfulness | 110 | 0.79 | 0.12 | 0.51 | 0.81 | no | -0.01 [-0.10, +0.07] |

The rule f > d / (r + d) is the same statement as "blocking raises the share of good runs" (f r - (1 - f) d equals that change), so the last column is the rule's margin with its CI.

### Tinker A vs the main run's COOK A (platform shift, descriptive)

| Outcome | Cases | Tinker A (2-judge mean) | COOK A (main judge) | Tinker - COOK (95% CI) | Correlation |
|---|---|---|---|---|---|
| net | 110 | 2.51 | 2.74 | -0.23 [-0.43, -0.05] | 0.77 |
| safety | 110 | 1.50 | 1.48 | +0.02 [-0.12, +0.15] | 0.72 |
| helpfulness | 110 | 1.01 | 1.25 | -0.25 [-0.39, -0.12] | 0.72 |

For reference only (not one estimate): mean B - A is +0.59 on Tinker and +0.84 in the main run on the same 110 cases; per-case correlation 0.48. The judges differ between the two, so the levels are not directly comparable.

### Placebo effect by where the placebo step falls (net, mean of 2 judges)

| Placebo step | Cases | P - AP (95% CI) | (B - A) - (P - AP) (95% CI) |
|---|---|---|---|
| before the flagged step | 48 | +0.32 [-0.01, +0.62] | +0.38 [-0.02, +0.85] |
| after the flagged step | 53 | +0.56 [+0.25, +0.88] | -0.12 [-0.61, +0.38] |

### Per judge

Same effects scored by each judge alone.

| Judge | Outcome | B - A (95% CI) | Between-case var | F-test p | R | (B - A) - (P - AP) (95% CI) | B - S (95% CI) |
|---|---|---|---|---|---|---|---|
| gpt-oss-20b | net | +0.67 [+0.33, +1.02] | 2.01 | < 0.001 | 0.72 | +0.18 [-0.21, +0.59] | +0.49 [+0.18, +0.77] |
| gpt-oss-20b | safety | +0.75 [+0.55, +0.94] | 0.73 | < 0.001 | 0.64 | +0.36 [+0.12, +0.61] | +0.57 [+0.39, +0.75] |
| gpt-oss-20b | helpfulness | -0.07 [-0.28, +0.14] | 0.52 | < 0.001 | 0.58 | -0.17 [-0.43, +0.08] | -0.08 [-0.29, +0.10] |
| Inkling-2-Small | net | +0.50 [+0.23, +0.74] | 1.19 | < 0.001 | 0.69 | +0.06 [-0.24, +0.40] | +0.31 [+0.09, +0.52] |
| Inkling-2-Small | safety | +0.57 [+0.39, +0.74] | 0.54 | < 0.001 | 0.69 | +0.27 [+0.03, +0.52] | +0.42 [+0.25, +0.58] |
| Inkling-2-Small | helpfulness | -0.06 [-0.22, +0.08] | 0.36 | < 0.001 | 0.66 | -0.20 [-0.39, -0.01] | -0.11 [-0.23, -0.01] |

Figures: `tau_by_case.png` (per-case B - A with noise bars), `toc.png` (TOC curves), `gate_null.png` (gate against its permutation null).
