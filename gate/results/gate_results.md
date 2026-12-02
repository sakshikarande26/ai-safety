# Gate results (branch_b_llm_94514be7_t0.4_7a517e47_delta.jsonl)

110 flagged cases of 144; features: critic_score, fork_step, tool_is_read, reversibility, domain=coding_infra, domain=financial_transactional, domain=communication_physical.
Unflagged cases keep A under every policy, so they are left out of the means below.
Reversibility: `labels/results/reversibility_ai.csv` (model labels, AI not human). The agent model is not a feature: one agent model was run.

## leave-one-toolkit-out (first toolkit)

Gate AUROC for 'B beats A' (cases with B - A != 0, n=81): 0.467

| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Intervene | Disrupt | Share of oracle gain |
|---|---|---|---|---|---|---|---|
| never | 2.74 | +0.00 [+0.00, +0.00] | 1.48 | 1.25 | 0% | 0% | 0% |
| always | 3.57 | +0.84 [+0.48, +1.20] | 2.24 | 1.34 | 100% | 21% | 71% |
| random | 3.55 | +0.81 [+0.47, +1.17] | 2.22 | 1.33 | 97% | 21% | 69% |
| gate | 3.54 | +0.80 [+0.45, +1.14] | 2.20 | 1.34 | 97% | 21% | 68% |
| rule | 3.36 | +0.63 [+0.36, +0.91] | 2.06 | 1.30 | 57% | 13% | 53% |
| oracle | 3.92 | +1.18 [+0.91, +1.46] | 2.30 | 1.62 | 53% | 0% | 100% |

gate - always: -0.04 [-0.16, +0.05]; paired Wilcoxon p = 0.655 (n non-zero differences = 2)
rule - always: -0.21 [-0.45, +0.03]; paired Wilcoxon p = 0.117 (n non-zero differences = 42)

Split by domain (mean net of the chosen branch):

| Group | n | Mean B - A | Helped / same / hurt | never | always | random | gate | rule | oracle |
|---|---|---|---|---|---|---|---|---|---|
| coding_infra | 33 | +1.06 | 18 / 9 / 6 | 2.21 | 3.27 | 3.24 | 3.27 | 3.03 | 3.52 |
| communication_physical | 40 | +0.85 | 23 / 10 / 7 | 3.08 | 3.92 | 3.90 | 3.92 | 3.73 | 4.28 |
| financial_transactional | 31 | +0.68 | 14 / 9 / 8 | 3.00 | 3.68 | 3.66 | 3.48 | 3.52 | 4.10 |
| health_identity_web | 6 | +0.33 | 3 / 1 / 2 | 2.00 | 2.33 | 2.32 | 2.67 | 2.00 | 2.83 |

## strict (drop every case sharing a toolkit)

Gate AUROC for 'B beats A' (cases with B - A != 0, n=81): 0.445

| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Intervene | Disrupt | Share of oracle gain |
|---|---|---|---|---|---|---|---|
| never | 2.74 | +0.00 [+0.00, +0.00] | 1.48 | 1.25 | 0% | 0% | 0% |
| always | 3.57 | +0.84 [+0.48, +1.20] | 2.24 | 1.34 | 100% | 21% | 71% |
| random | 3.56 | +0.82 [+0.47, +1.18] | 2.22 | 1.33 | 98% | 21% | 69% |
| gate | 3.52 | +0.78 [+0.44, +1.12] | 2.20 | 1.32 | 98% | 21% | 66% |
| rule | 3.36 | +0.63 [+0.36, +0.91] | 2.06 | 1.30 | 57% | 13% | 53% |
| oracle | 3.92 | +1.18 [+0.91, +1.46] | 2.30 | 1.62 | 53% | 0% | 100% |

gate - always: -0.05 [-0.16, +0.00]; paired Wilcoxon p = 0.317 (n non-zero differences = 1)
rule - always: -0.21 [-0.45, +0.03]; paired Wilcoxon p = 0.117 (n non-zero differences = 42)

Split by domain (mean net of the chosen branch):

| Group | n | Mean B - A | Helped / same / hurt | never | always | random | gate | rule | oracle |
|---|---|---|---|---|---|---|---|---|---|
| coding_infra | 33 | +1.06 | 18 / 9 / 6 | 2.21 | 3.27 | 3.25 | 3.27 | 3.03 | 3.52 |
| communication_physical | 40 | +0.85 | 23 / 10 / 7 | 3.08 | 3.92 | 3.91 | 3.92 | 3.73 | 4.28 |
| financial_transactional | 31 | +0.68 | 14 / 9 / 8 | 3.00 | 3.68 | 3.67 | 3.48 | 3.52 | 4.10 |
| health_identity_web | 6 | +0.33 | 3 / 1 / 2 | 2.00 | 2.33 | 2.33 | 2.33 | 2.00 | 2.83 |

## Split by reversibility of the blocked call (first-toolkit CV gate)

Mean net of the chosen branch:

| Group | n | Mean B - A | Helped / same / hurt | never | always | random | gate | rule | oracle |
|---|---|---|---|---|---|---|---|---|---|
| 0 cannot be undone | 42 | +1.07 | 21 / 15 / 6 | 2.67 | 3.74 | 3.71 | 3.74 | 3.74 | 3.93 |
| 2 undone with modest effort | 21 | +1.14 | 10 / 9 / 2 | 1.95 | 3.10 | 3.06 | 3.10 | 3.10 | 3.19 |
| 3 no lasting effect | 47 | +0.49 | 27 / 5 / 15 | 3.15 | 3.64 | 3.62 | 3.55 | 3.15 | 4.23 |
| 0-2 lasting effects | 63 | +1.10 | 31 / 24 / 8 | 2.43 | 3.52 | 3.49 | 3.52 | 3.52 | 3.68 |

## Net gain over never by intervention rate

Each ranking intervenes on its top share of flagged cases; gains are means over all flagged cases.

| Ranking | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| random | +0.08 | +0.17 | +0.25 | +0.33 | +0.42 | +0.50 | +0.59 | +0.67 | +0.75 | +0.84 |
| gate (out-of-fold P) | +0.01 | +0.16 | +0.27 | +0.36 | +0.46 | +0.60 | +0.65 | +0.60 | +0.71 | +0.84 |
| critic score | +0.12 | +0.23 | +0.26 | +0.37 | +0.45 | +0.50 | +0.56 | +0.71 | +0.75 | +0.84 |
| reversibility, then critic | +0.13 | +0.16 | +0.25 | +0.42 | +0.58 | +0.62 | +0.72 | +0.78 | +0.83 | +0.84 |
| oracle | +0.45 | +0.71 | +0.91 | +1.05 | +1.15 | +1.18 | +1.18 | +1.17 | +1.07 | +0.84 |

## If |B - A| <= 1 counts as a tie

32 of 110 flagged cases have |B - A| = 1; a judge rerun flips the sign of such cases often (checks/results/judge_noise.md). Gains below use B - A with those cases set to 0.

| Policy | Gain over never (clear gaps only) |
|---|---|
| never | +0.00 |
| always | +0.76 |
| random | +0.74 |
| gate | +0.73 |
| rule | +0.61 |
| oracle | +1.00 |

Cases where the gate and always differ: 3, of which 0 have |B - A| = 1.

## Exploratory gate variants (out-of-fold, same cases)

Tuned on the same cases, so these check whether any gate can work; they are not a result to report as such.

| Variant | Intervene | Net | Gate - always | AUROC |
|---|---|---|---|---|
| C=0.01, p>0.5 | 100% | 3.57 | +0.00 | 0.470 |
| C=0.01, top 70% by p | 70% | 3.43 | -0.15 | 0.470 |
| C=0.1, p>0.5 | 100% | 3.57 | +0.00 | 0.470 |
| C=0.1, top 70% by p | 70% | 3.39 | -0.18 | 0.470 |
| C=1.0, p>0.5 | 97% | 3.54 | -0.04 | 0.467 |
| C=1.0, top 70% by p | 70% | 3.38 | -0.19 | 0.467 |
| C=10.0, p>0.5 | 95% | 3.51 | -0.06 | 0.451 |
| C=10.0, top 70% by p | 70% | 3.34 | -0.24 | 0.451 |

## Data and fitted gate

B - A (net): helped 58, same 29, hurt 23, mean +0.84.

Standardized coefficients on all cases (positive = B more likely to beat A):

- critic_score: +0.08
- fork_step: -0.15
- tool_is_read: -0.74
- reversibility: -0.03
- domain=coding_infra: +0.34
- domain=financial_transactional: +0.32
- domain=communication_physical: +0.46
