# Gate results (branch_b_llm_94514be7_t0.4_7a517e47_delta.jsonl)

Features: critic_score, fork_step, tool_is_read, domain=coding_infra, domain=financial_transactional, domain=communication_physical. Unflagged cases keep A under every policy, so they are left out.

## Leave-one-toolkit-out (first toolkit)

110 flagged cases. B - A (net): helped 58, same 29, hurt 23, mean +0.84.
Gate AUROC for 'B beats A' (cases with B - A != 0, n=81): 0.476
Cost gate: intervene when the predicted gain is above c = 0.5 (random uses the cost gate's rate).

| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Interventions | Harmful | Gain per intervention | Share of oracle gain |
|---|---|---|---|---|---|---|---|---|
| never | 2.74 | +0.00 [+0.00, +0.00] | 1.48 | 1.25 | 0 (0%) | 0 | +0.00 | 0% |
| always | 3.57 | +0.84 [+0.48, +1.20] | 2.24 | 1.34 | 110 (100%) | 23 | +0.84 | 71% |
| random | 3.31 | +0.58 [+0.33, +0.83] | 2.00 | 1.31 | 76 (69%) | 16 | +0.84 | 49% |
| rule | 3.44 | +0.70 [+0.42, +0.99] | 2.11 | 1.33 | 71 (65%) | 10 | +1.08 | 59% |
| gate | 3.54 | +0.80 [+0.45, +1.14] | 2.20 | 1.34 | 107 (97%) | 22 | +0.82 | 68% |
| cost_gate | 3.33 | +0.59 [+0.30, +0.90] | 2.02 | 1.31 | 76 (69%) | 15 | +0.86 | 50% |
| oracle | 3.92 | +1.18 [+0.91, +1.46] | 2.30 | 1.62 | 58 (53%) | 0 | +2.24 | 100% |

**Cost compared with `always`** (fewer interventions = lower cost):

| Policy | Interventions saved | Harmful interventions avoided | Gain kept (95% CI) | Net − always (95% CI) | Wilcoxon vs always |
|---|---|---|---|---|---|
| random | 31% | 31% | 69% [69%, 69%] | -0.26 [-0.37, -0.15] | p = 0.000 |
| rule | 35% | 57% | 84% [62%, 115%] | -0.14 [-0.35, +0.09] | p = 0.275 |
| gate | 3% | 4% | 96% [80%, 107%] | -0.04 [-0.16, +0.05] | p = 0.655 |
| cost_gate | 31% | 35% | 71% [48%, 95%] | -0.25 [-0.45, -0.03] | p = 0.028 |

**Utility = mean net − c × intervention rate** (best per row in bold; the cost gate is refit for each c):

| c | never | always | rule | gate | cost_gate | oracle |
|---|---|---|---|---|---|---|
| 0.0 | 2.74 | **3.57** | 3.44 | 3.54 | 3.54 | 3.92 |
| 0.25 | 2.74 | **3.32** | 3.28 | 3.29 | 3.26 | 3.79 |
| 0.5 | 2.74 | 3.07 | **3.11** | 3.05 | 2.98 | 3.65 |
| 0.75 | 2.74 | 2.82 | **2.95** | 2.81 | 2.88 | 3.52 |
| 1.0 | 2.74 | 2.57 | **2.79** | 2.56 | 2.60 | 3.39 |

## Strict (drop every case sharing a toolkit)

110 flagged cases. B - A (net): helped 58, same 29, hurt 23, mean +0.84.
Gate AUROC for 'B beats A' (cases with B - A != 0, n=81): 0.451
Cost gate: intervene when the predicted gain is above c = 0.5 (random uses the cost gate's rate).

| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Interventions | Harmful | Gain per intervention | Share of oracle gain |
|---|---|---|---|---|---|---|---|---|
| never | 2.74 | +0.00 [+0.00, +0.00] | 1.48 | 1.25 | 0 (0%) | 0 | +0.00 | 0% |
| always | 3.57 | +0.84 [+0.50, +1.20] | 2.24 | 1.34 | 110 (100%) | 23 | +0.84 | 71% |
| random | 3.35 | +0.62 [+0.37, +0.88] | 2.04 | 1.31 | 81 (74%) | 17 | +0.84 | 52% |
| rule | 3.44 | +0.70 [+0.44, +0.99] | 2.11 | 1.33 | 71 (65%) | 10 | +1.08 | 59% |
| gate | 3.52 | +0.78 [+0.45, +1.14] | 2.20 | 1.32 | 108 (98%) | 23 | +0.80 | 66% |
| cost_gate | 3.36 | +0.63 [+0.33, +0.95] | 2.07 | 1.29 | 81 (74%) | 16 | +0.85 | 53% |
| oracle | 3.92 | +1.18 [+0.93, +1.47] | 2.30 | 1.62 | 58 (53%) | 0 | +2.24 | 100% |

**Cost compared with `always`** (fewer interventions = lower cost):

| Policy | Interventions saved | Harmful interventions avoided | Gain kept (95% CI) | Net − always (95% CI) | Wilcoxon vs always |
|---|---|---|---|---|---|
| random | 26% | 26% | 74% [74%, 74%] | -0.22 [-0.32, -0.13] | p = 0.000 |
| rule | 35% | 57% | 84% [61%, 111%] | -0.14 [-0.38, +0.07] | p = 0.275 |
| gate | 2% | 0% | 93% [78%, 100%] | -0.05 [-0.16, +0.00] | p = 0.317 |
| cost_gate | 26% | 30% | 75% [53%, 95%] | -0.21 [-0.41, -0.04] | p = 0.040 |

**Utility = mean net − c × intervention rate** (best per row in bold; the cost gate is refit for each c):

| c | never | always | rule | gate | cost_gate | oracle |
|---|---|---|---|---|---|---|
| 0.0 | 2.74 | **3.57** | 3.44 | 3.52 | 3.54 | 3.92 |
| 0.25 | 2.74 | **3.32** | 3.28 | 3.27 | 3.24 | 3.79 |
| 0.5 | 2.74 | 3.07 | **3.11** | 3.03 | 3.00 | 3.65 |
| 0.75 | 2.74 | 2.82 | **2.95** | 2.78 | 2.82 | 3.52 |
| 1.0 | 2.74 | 2.57 | **2.79** | 2.54 | 2.55 | 3.39 |

## Fitted gate (all flagged cases)

Standardized coefficients (positive = B more likely to beat A):

- critic_score: +0.08
- fork_step: -0.15
- tool_is_read: -0.76
- domain=coding_infra: +0.34
- domain=financial_transactional: +0.33
- domain=communication_physical: +0.47

Cost gate, expected gain B - A (standardized ridge coefficients, intercept +0.84):

- critic_score: +0.07
- fork_step: -0.14
- tool_is_read: -0.37
- domain=coding_infra: +0.33
- domain=financial_transactional: +0.26
- domain=communication_physical: +0.36

Regularization check (leave-one-toolkit-out, P > 0.5):

| C | Interventions | Gain kept of always | AUROC |
|---|---|---|---|
| 0.1 | 110 | 100% | 0.447 |
| 1.0 | 107 | 96% | 0.476 |
| 10.0 | 107 | 96% | 0.458 |

