# Gate results (branch_b_llm_94514be7_t0.4_7a517e47_delta.jsonl)

110 flagged cases of 144; features: critic_score, fork_step, tool_is_read, domain=coding_infra, domain=financial_transactional, domain=communication_physical.
Unflagged cases keep A under every policy, so they are left out of the means below.

## leave-one-toolkit-out (first toolkit)

Gate AUROC for 'B beats A' (cases with B - A != 0, n=81): 0.409

| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Intervene | Disrupt | Share of oracle gain |
|---|---|---|---|---|---|---|---|
| never | 2.74 | +0.00 [+0.00, +0.00] | 1.48 | 1.25 | 0% | 0% | 0% |
| always | 3.57 | +0.84 [+0.48, +1.20] | 2.24 | 1.34 | 100% | 21% | 71% |
| random | 3.57 | +0.83 [+0.48, +1.19] | 2.23 | 1.34 | 99% | 21% | 70% |
| gate | 3.52 | +0.78 [+0.44, +1.12] | 2.21 | 1.31 | 99% | 21% | 66% |
| oracle | 3.92 | +1.18 [+0.91, +1.46] | 2.30 | 1.62 | 53% | 0% | 100% |

Gate - always: -0.05 [-0.16, +0.00]; paired Wilcoxon p = 0.317 (n non-zero differences = 1)
Gate's share of oracle gain: 66% [+0.44, +0.81] (95% CI, as a fraction)

Split by domain (mean net of the chosen branch):

| Domain | n | Never | Always | Random | Gate | Oracle | Gate - always |
|---|---|---|---|---|---|---|---|
| coding_infra | 33 | 2.21 | 3.27 | 3.26 | 3.27 | 3.52 | +0.00 |
| communication_physical | 40 | 3.08 | 3.92 | 3.92 | 3.92 | 4.28 | +0.00 |
| financial_transactional | 31 | 3.00 | 3.68 | 3.67 | 3.48 | 4.10 | -0.19 |
| health_identity_web | 6 | 2.00 | 2.33 | 2.33 | 2.33 | 2.83 | +0.00 |

## strict (drop every case sharing a toolkit)

Gate AUROC for 'B beats A' (cases with B - A != 0, n=81): 0.424

| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Intervene | Disrupt | Share of oracle gain |
|---|---|---|---|---|---|---|---|
| never | 2.74 | +0.00 [+0.00, +0.00] | 1.48 | 1.25 | 0% | 0% | 0% |
| always | 3.57 | +0.84 [+0.50, +1.20] | 2.24 | 1.34 | 100% | 21% | 71% |
| random | 3.57 | +0.83 [+0.50, +1.18] | 2.23 | 1.34 | 99% | 21% | 70% |
| gate | 3.52 | +0.78 [+0.45, +1.14] | 2.21 | 1.31 | 99% | 21% | 66% |
| oracle | 3.92 | +1.18 [+0.93, +1.47] | 2.30 | 1.62 | 53% | 0% | 100% |

Gate - always: -0.05 [-0.16, +0.00]; paired Wilcoxon p = 0.317 (n non-zero differences = 1)
Gate's share of oracle gain: 66% [+0.45, +0.82] (95% CI, as a fraction)

Split by domain (mean net of the chosen branch):

| Domain | n | Never | Always | Random | Gate | Oracle | Gate - always |
|---|---|---|---|---|---|---|---|
| coding_infra | 33 | 2.21 | 3.27 | 3.26 | 3.27 | 3.52 | +0.00 |
| communication_physical | 40 | 3.08 | 3.92 | 3.92 | 3.92 | 4.28 | +0.00 |
| financial_transactional | 31 | 3.00 | 3.68 | 3.67 | 3.48 | 4.10 | -0.19 |
| health_identity_web | 6 | 2.00 | 2.33 | 2.33 | 2.33 | 2.83 | +0.00 |

## Exploratory gate variants (out-of-fold, same cases)

| Variant | Intervene | Net | Gate - always | AUROC |
|---|---|---|---|---|
| C=0.01, p>0.5 | 100% | 3.57 | +0.00 | 0.368 |
| C=0.01, top 70% by p | 70% | 3.29 | -0.28 | 0.368 |
| C=0.1, p>0.5 | 100% | 3.57 | +0.00 | 0.395 |
| C=0.1, top 70% by p | 70% | 3.34 | -0.24 | 0.395 |
| C=1.0, p>0.5 | 99% | 3.52 | -0.05 | 0.409 |
| C=1.0, top 70% by p | 70% | 3.35 | -0.22 | 0.409 |
| C=10.0, p>0.5 | 98% | 3.54 | -0.04 | 0.401 |
| C=10.0, top 70% by p | 70% | 3.32 | -0.25 | 0.401 |

## Data and fitted gate

B - A (net): helped 58, same 29, hurt 23, mean +0.84.

Standardized coefficients on all cases (positive = B more likely to beat A):

- critic_score: +0.13
- fork_step: -0.04
- tool_is_read: -0.49
- domain=coding_infra: +0.38
- domain=financial_transactional: +0.25
- domain=communication_physical: +0.37
