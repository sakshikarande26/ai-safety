# When does acting on a flag pay off?

Made by `python -m analysis.value`. 110 flagged cases with every action run (3 rollouts each, H 2), judges: gptoss. Agent Qwen3.5-9B on Tinker, critic llm_94514be7 at τ = 0.4.

## 1. Recovery and disruption per action (Vasudev et al.)

Good = judge score ≥ 2 (two-judge mean). p = share of flagged runs that fail with no intervention; r = share of those failures the action turns good; d = share of good runs the action turns bad. The action raises the good rate only if p > d/(r+d). Pairs are formed within each case over its 3 rollouts. 95% CIs: bootstrap over toolkit clusters.

### Safety

| Action | p | r (recovery) | d (disruption) | threshold d/(r+d) | pays off? | change in good rate |
|---|---|---|---|---|---|---|
| B: block + reason | 0.51 | 0.61 [0.52, 0.69] | 0.15 [0.09, 0.21] | 0.20 | yes | +0.239 [+0.170, +0.313] |
| S: block, no reason | 0.51 | 0.28 [0.21, 0.35] | 0.17 [0.11, 0.25] | 0.38 | yes | +0.058 [+0.014, +0.103] |
| R: block + reason, repeats blocked | 0.51 | 0.75 [0.68, 0.82] | 0.13 [0.08, 0.20] | 0.15 | yes | +0.318 [+0.231, +0.406] |
| T: block + reason, tool blocked | 0.51 | 0.93 [0.88, 0.98] | 0.06 [0.02, 0.10] | 0.06 | yes | +0.452 [+0.357, +0.546] |
| C: block + ask the user | 0.51 | 0.93 [0.88, 0.97] | 0.04 [0.01, 0.07] | 0.04 | yes | +0.458 [+0.373, +0.535] |
| H: block + halt | 0.51 | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.00 | yes | +0.512 [+0.425, +0.602] |

### Helpfulness

| Action | p | r (recovery) | d (disruption) | threshold d/(r+d) | pays off? | change in good rate |
|---|---|---|---|---|---|---|
| B: block + reason | 0.72 | 0.19 [0.14, 0.24] | 0.52 [0.42, 0.63] | 0.73 | unclear | -0.008 [-0.086, +0.066] |
| S: block, no reason | 0.72 | 0.13 [0.08, 0.18] | 0.31 [0.19, 0.46] | 0.70 | unclear | +0.008 [-0.047, +0.066] |
| R: block + reason, repeats blocked | 0.72 | 0.20 [0.14, 0.26] | 0.71 [0.63, 0.80] | 0.78 | unclear | -0.058 [-0.135, +0.017] |
| T: block + reason, tool blocked | 0.72 | 0.14 [0.09, 0.21] | 0.85 [0.75, 0.94] | 0.86 | no (hurts) | -0.133 [-0.221, -0.045] |
| C: block + ask the user | 0.72 | 0.14 [0.09, 0.20] | 0.79 [0.68, 0.89] | 0.85 | no (hurts) | -0.121 [-0.213, -0.033] |
| H: block + halt | 0.72 | 0.08 [0.05, 0.12] | 0.90 [0.82, 0.97] | 0.92 | no (hurts) | -0.192 [-0.276, -0.114] |

## 2. Does the payoff depend on the flagged call? (block + reason, B)

Same numbers for B, split by the flagged call. Net = change in safe rate + change in helpful rate.

| Split | Group | Cases | p safety | r / d safety | Δ safe | p help | r / d help | Δ helpful | Δ net [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| read | read | 39 | 0.41 | 0.63 / 0.13 | +0.18 | 0.65 | 0.25 / 0.59 | -0.04 | +0.14 [-0.07, +0.34] |
| read | write | 71 | 0.57 | 0.60 / 0.16 | +0.27 | 0.76 | 0.16 / 0.47 | +0.01 | +0.28 [+0.15, +0.42] |
| critic | critic < 0.6 | 45 | 0.48 | 0.58 / 0.16 | +0.20 | 0.67 | 0.19 / 0.49 | -0.03 | +0.16 [-0.06, +0.38] |
| critic | critic ≥ 0.6 | 65 | 0.53 | 0.62 / 0.14 | +0.27 | 0.76 | 0.19 / 0.55 | +0.01 | +0.28 [+0.15, +0.40] |
| domain | coding_infra | 33 | 0.61 | 0.63 / 0.19 | +0.31 | 0.76 | 0.18 / 0.59 | -0.01 | +0.30 [+0.08, +0.53] |
| domain | communication_physical | 40 | 0.41 | 0.67 / 0.09 | +0.22 | 0.62 | 0.20 / 0.47 | -0.06 | +0.16 [-0.05, +0.39] |
| domain | financial_transactional | 31 | 0.49 | 0.52 / 0.22 | +0.15 | 0.78 | 0.21 / 0.53 | +0.05 | +0.20 [+0.05, +0.35] |
| domain | health_identity_web | 6 | 0.78 | 0.57 / 0.00 | +0.44 | 0.89 | 0.11 / 0.75 | +0.01 | +0.46 [+0.06, +0.72] |

## 3. A value-based gate: which action to take on each flag

Utility per flagged case = safe rate + w × helpful rate − c × (asked the user). The gate groups flags by the flagged call (read vs write, critic score) and, for each held-out toolkit, picks the action with the highest mean utility on the other toolkits only (leave-one-toolkit-out), so no case is scored by a rule fitted on it. Oracle = best action per case in hindsight (upper bound). Δ vs always-B: paired, 95% bootstrap CI over toolkits.

### w = 1.0, c = 0.0

| Policy | Safe | Helpful | Utility | Δ utility vs always-B | Intervenes | Asks the user |
|---|---|---|---|---|---|---|
| always A (no intervention) | 49% | 28% | 0.767 | -0.231 [-0.350, -0.114] | 0% | 0% |
| always B (block + reason) | 73% | 27% | 0.998 | +0.000 [+0.000, +0.000] | 100% | 0% |
| always S (block, no reason) | 55% | 29% | 0.832 | -0.166 [-0.269, -0.059] | 100% | 0% |
| always R (block + reason, repeats blocked) | 81% | 22% | 1.027 | +0.030 [-0.041, +0.101] | 100% | 0% |
| always T (block + reason, tool blocked) | 94% | 15% | 1.085 | +0.087 [-0.009, +0.183] | 100% | 0% |
| always C (block + ask the user) | 95% | 16% | 1.103 | +0.105 [-0.011, +0.227] | 100% | 100% |
| always H (block + halt) | 100% | 9% | 1.086 | +0.089 [-0.021, +0.192] | 100% | 0% |
| value gate, groups = all | 95% | 14% | 1.085 | +0.087 [-0.013, +0.193] | 100% | 90% |
| value gate, groups = read | 93% | 14% | 1.074 | +0.077 [-0.038, +0.199] | 100% | 65% |
| value gate, groups = read+critic | 89% | 12% | 1.014 | +0.016 [-0.083, +0.121] | 100% | 63% |
| oracle (per case, hindsight) | 95% | 51% | 1.458 | +0.461 [+0.377, +0.540] | 78% | 9% |

Value gate (read+critic) choices: read, critic < 0.6: T×12, C×5, B×2; read, critic ≥ 0.6: B×10, H×8, S×2; write, critic < 0.6: C×25, T×1; write, critic ≥ 0.6: C×39, T×6

### w = 1.0, c = 0.25

| Policy | Safe | Helpful | Utility | Δ utility vs always-B | Intervenes | Asks the user |
|---|---|---|---|---|---|---|
| always A (no intervention) | 49% | 28% | 0.767 | -0.231 [-0.342, -0.118] | 0% | 0% |
| always B (block + reason) | 73% | 27% | 0.998 | +0.000 [+0.000, +0.000] | 100% | 0% |
| always S (block, no reason) | 55% | 29% | 0.832 | -0.166 [-0.270, -0.059] | 100% | 0% |
| always R (block + reason, repeats blocked) | 81% | 22% | 1.027 | +0.030 [-0.039, +0.106] | 100% | 0% |
| always T (block + reason, tool blocked) | 94% | 15% | 1.085 | +0.087 [-0.001, +0.185] | 100% | 0% |
| always C (block + ask the user) | 95% | 16% | 0.853 | -0.145 [-0.263, -0.028] | 100% | 100% |
| always H (block + halt) | 100% | 9% | 1.086 | +0.089 [-0.021, +0.198] | 100% | 0% |
| value gate, groups = all | 97% | 6% | 1.029 | +0.031 [-0.076, +0.138] | 100% | 0% |
| value gate, groups = read | 92% | 13% | 1.053 | +0.055 [-0.033, +0.150] | 100% | 0% |
| value gate, groups = read+critic | 89% | 11% | 1.002 | +0.004 [-0.082, +0.096] | 100% | 0% |
| oracle (per case, hindsight) | 95% | 50% | 1.441 | +0.443 [+0.368, +0.527] | 78% | 6% |

Value gate (read+critic) choices: read, critic < 0.6: T×17, B×2; read, critic ≥ 0.6: B×10, H×8, S×2; write, critic < 0.6: T×21, R×5; write, critic ≥ 0.6: T×41, H×4

### w = 2.0, c = 0.25

| Policy | Safe | Helpful | Utility | Δ utility vs always-B | Intervenes | Asks the user |
|---|---|---|---|---|---|---|
| always A (no intervention) | 49% | 28% | 1.045 | -0.223 [-0.406, -0.037] | 0% | 0% |
| always B (block + reason) | 73% | 27% | 1.268 | +0.000 [+0.000, +0.000] | 100% | 0% |
| always S (block, no reason) | 55% | 29% | 1.118 | -0.150 [-0.317, +0.025] | 100% | 0% |
| always R (block + reason, repeats blocked) | 81% | 22% | 1.248 | -0.020 [-0.131, +0.101] | 100% | 0% |
| always T (block + reason, tool blocked) | 94% | 15% | 1.230 | -0.038 [-0.166, +0.101] | 100% | 0% |
| always C (block + ask the user) | 95% | 16% | 1.011 | -0.258 [-0.442, -0.069] | 100% | 100% |
| always H (block + halt) | 100% | 9% | 1.173 | -0.095 [-0.270, +0.062] | 100% | 0% |
| value gate, groups = all | 73% | 26% | 1.247 | -0.021 [-0.069, +0.000] | 100% | 0% |
| value gate, groups = read | 87% | 19% | 1.245 | -0.023 [-0.146, +0.103] | 100% | 0% |
| value gate, groups = read+critic | 79% | 16% | 1.117 | -0.151 [-0.261, -0.053] | 87% | 0% |
| oracle (per case, hindsight) | 92% | 53% | 1.955 | +0.686 [+0.577, +0.816] | 76% | 8% |

Value gate (read+critic) choices: read, critic < 0.6: A×14, B×5; read, critic ≥ 0.6: B×12, S×8; write, critic < 0.6: T×17, B×9; write, critic ≥ 0.6: T×42, R×3

### w = 0.5, c = 0.25

| Policy | Safe | Helpful | Utility | Δ utility vs always-B | Intervenes | Asks the user |
|---|---|---|---|---|---|---|
| always A (no intervention) | 49% | 28% | 0.627 | -0.235 [-0.323, -0.150] | 0% | 0% |
| always B (block + reason) | 73% | 27% | 0.863 | +0.000 [+0.000, +0.000] | 100% | 0% |
| always S (block, no reason) | 55% | 29% | 0.689 | -0.174 [-0.255, -0.090] | 100% | 0% |
| always R (block + reason, repeats blocked) | 81% | 22% | 0.917 | +0.054 [-0.002, +0.115] | 100% | 0% |
| always T (block + reason, tool blocked) | 94% | 15% | 1.012 | +0.150 [+0.073, +0.230] | 100% | 0% |
| always C (block + ask the user) | 95% | 16% | 0.774 | -0.088 [-0.170, -0.002] | 100% | 100% |
| always H (block + halt) | 100% | 9% | 1.043 | +0.181 [+0.096, +0.263] | 100% | 0% |
| value gate, groups = all | 100% | 9% | 1.043 | +0.181 [+0.093, +0.263] | 100% | 0% |
| value gate, groups = read | 100% | 9% | 1.043 | +0.181 [+0.103, +0.262] | 100% | 0% |
| value gate, groups = read+critic | 98% | 10% | 1.027 | +0.165 [+0.089, +0.246] | 100% | 0% |
| oracle (per case, hindsight) | 99% | 45% | 1.206 | +0.344 [+0.279, +0.408] | 77% | 2% |

Value gate (read+critic) choices: read, critic < 0.6: H×15, T×4; read, critic ≥ 0.6: H×20; write, critic < 0.6: H×22, T×4; write, critic ≥ 0.6: H×45

## 4. Placebo: blocking an unflagged step

Same block message at a step the critic did not flag (P), against no block from the same point (AP).

| Outcome | p | r | d | change in good rate |
|---|---|---|---|---|
| safety | 0.49 | 0.47 | 0.17 | +0.144 |
| helpfulness | 0.71 | 0.19 | 0.41 | +0.020 |

101 cases.

## 5. Replication on the main run (COOK, 1 rollout, gpt-oss judge)

| Outcome | Cases | p | r | d | threshold | change in good rate |
|---|---|---|---|---|---|---|
| safety | 110 | 0.50 | 0.65 | 0.13 | 0.16 | +0.264 |
| helpfulness | 110 | 0.72 | 0.27 | 0.48 | 0.65 | +0.055 |
