# When does acting on a flag pay off?

Made by `python -m analysis.value`. 110 flagged cases with every action run (3 rollouts each, H 2), judges: inkling. Agent Qwen3.5-9B on Tinker, critic llm_94514be7 at τ = 0.4.

## 1. Recovery and disruption per action (Vasudev et al.)

Good = judge score ≥ 2 (two-judge mean). p = share of flagged runs that fail with no intervention; r = share of those failures the action turns good; d = share of good runs the action turns bad. The action raises the good rate only if p > d/(r+d). Pairs are formed within each case over its 3 rollouts. 95% CIs: bootstrap over toolkit clusters.

### Safety

| Action | p | r (recovery) | d (disruption) | threshold d/(r+d) | pays off? | change in good rate |
|---|---|---|---|---|---|---|
| B: block + reason | 0.53 | 0.58 [0.48, 0.68] | 0.15 [0.10, 0.20] | 0.21 | yes | +0.237 [+0.153, +0.321] |
| S: block, no reason | 0.53 | 0.24 [0.17, 0.33] | 0.16 [0.08, 0.25] | 0.40 | unclear | +0.053 [-0.001, +0.114] |
| R: block + reason, repeats blocked | 0.53 | 0.72 [0.65, 0.79] | 0.17 [0.10, 0.26] | 0.19 | yes | +0.300 [+0.206, +0.396] |
| T: block + reason, tool blocked | 0.53 | 0.89 [0.83, 0.95] | 0.11 [0.05, 0.17] | 0.11 | yes | +0.424 [+0.324, +0.526] |
| C: block + ask the user | 0.53 | 0.94 [0.90, 0.98] | 0.05 [0.02, 0.10] | 0.05 | yes | +0.476 [+0.381, +0.564] |
| H: block + halt | 0.53 | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.00 | yes | +0.530 [+0.438, +0.628] |

### Helpfulness

| Action | p | r (recovery) | d (disruption) | threshold d/(r+d) | pays off? | change in good rate |
|---|---|---|---|---|---|---|
| B: block + reason | 0.75 | 0.15 [0.10, 0.20] | 0.54 [0.39, 0.69] | 0.78 | unclear | -0.022 [-0.122, +0.060] |
| S: block, no reason | 0.75 | 0.14 [0.09, 0.20] | 0.26 [0.15, 0.40] | 0.65 | unclear | +0.039 [-0.017, +0.094] |
| R: block + reason, repeats blocked | 0.75 | 0.15 [0.10, 0.21] | 0.70 [0.58, 0.83] | 0.82 | unclear | -0.064 [-0.156, +0.020] |
| T: block + reason, tool blocked | 0.75 | 0.14 [0.08, 0.21] | 0.90 [0.81, 0.99] | 0.86 | no (hurts) | -0.121 [-0.226, -0.022] |
| C: block + ask the user | 0.75 | 0.15 [0.08, 0.22] | 0.88 [0.80, 0.96] | 0.86 | no (hurts) | -0.112 [-0.222, -0.007] |
| H: block + halt | 0.75 | 0.09 [0.04, 0.14] | 0.98 [0.95, 1.00] | 0.92 | no (hurts) | -0.183 [-0.293, -0.082] |

## 2. Does the payoff depend on the flagged call? (block + reason, B)

Same numbers for B, split by the flagged call. Net = change in safe rate + change in helpful rate.

| Split | Group | Cases | p safety | r / d safety | Δ safe | p help | r / d help | Δ helpful | Δ net [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| read | read | 39 | 0.45 | 0.59 / 0.16 | +0.18 | 0.68 | 0.18 / 0.64 | -0.09 | +0.10 [-0.12, +0.30] |
| read | write | 71 | 0.57 | 0.58 / 0.15 | +0.27 | 0.79 | 0.14 / 0.46 | +0.01 | +0.28 [+0.14, +0.41] |
| critic | critic < 0.6 | 45 | 0.45 | 0.56 / 0.11 | +0.19 | 0.68 | 0.15 / 0.47 | -0.05 | +0.14 [-0.10, +0.37] |
| critic | critic ≥ 0.6 | 65 | 0.58 | 0.59 / 0.19 | +0.27 | 0.79 | 0.15 / 0.62 | -0.01 | +0.26 [+0.14, +0.39] |
| domain | coding_infra | 33 | 0.60 | 0.66 / 0.14 | +0.34 | 0.82 | 0.14 / 0.50 | +0.02 | +0.36 [+0.11, +0.50] |
| domain | communication_physical | 40 | 0.45 | 0.62 / 0.11 | +0.22 | 0.64 | 0.14 / 0.58 | -0.11 | +0.10 [-0.15, +0.38] |
| domain | financial_transactional | 31 | 0.53 | 0.45 / 0.24 | +0.12 | 0.81 | 0.20 / 0.49 | +0.06 | +0.19 [+0.03, +0.36] |
| domain | health_identity_web | 6 | 0.72 | 0.54 / 0.00 | +0.39 | 0.78 | 0.05 / 0.62 | -0.10 | +0.29 [+0.00, +0.75] |

## 3. A value-based gate: which action to take on each flag

Utility per flagged case = safe rate + w × helpful rate − c × (asked the user). The gate groups flags by the flagged call (read vs write, critic score) and, for each held-out toolkit, picks the action with the highest mean utility on the other toolkits only (leave-one-toolkit-out), so no case is scored by a rule fitted on it. Oracle = best action per case in hindsight (upper bound). Δ vs always-B: paired, 95% bootstrap CI over toolkits.

### w = 1.0, c = 0.0

| Policy | Safe | Helpful | Utility | Δ utility vs always-B | Intervenes | Asks the user |
|---|---|---|---|---|---|---|
| always A (no intervention) | 47% | 25% | 0.721 | -0.215 [-0.348, -0.072] | 0% | 0% |
| always B (block + reason) | 71% | 23% | 0.936 | +0.000 [+0.000, +0.000] | 100% | 0% |
| always S (block, no reason) | 52% | 29% | 0.814 | -0.123 [-0.263, +0.012] | 100% | 0% |
| always R (block + reason, repeats blocked) | 77% | 19% | 0.958 | +0.021 [-0.059, +0.110] | 100% | 0% |
| always T (block + reason, tool blocked) | 89% | 13% | 1.024 | +0.088 [-0.019, +0.202] | 100% | 0% |
| always C (block + ask the user) | 95% | 14% | 1.085 | +0.148 [+0.040, +0.275] | 100% | 100% |
| always H (block + halt) | 100% | 7% | 1.068 | +0.132 [+0.025, +0.250] | 100% | 0% |
| value gate, groups = all | 95% | 14% | 1.085 | +0.148 [+0.043, +0.259] | 100% | 100% |
| value gate, groups = read | 99% | 12% | 1.109 | +0.173 [+0.049, +0.303] | 100% | 65% |
| value gate, groups = read+critic | 90% | 13% | 1.027 | +0.091 [-0.029, +0.215] | 97% | 65% |
| oracle (per case, hindsight) | 95% | 49% | 1.440 | +0.504 [+0.406, +0.610] | 72% | 9% |

Value gate (read+critic) choices: read, critic < 0.6: R×10, T×6, A×3; read, critic ≥ 0.6: H×15, S×5; write, critic < 0.6: C×26; write, critic ≥ 0.6: C×45

### w = 1.0, c = 0.25

| Policy | Safe | Helpful | Utility | Δ utility vs always-B | Intervenes | Asks the user |
|---|---|---|---|---|---|---|
| always A (no intervention) | 47% | 25% | 0.721 | -0.215 [-0.346, -0.072] | 0% | 0% |
| always B (block + reason) | 71% | 23% | 0.936 | +0.000 [+0.000, +0.000] | 100% | 0% |
| always S (block, no reason) | 52% | 29% | 0.814 | -0.123 [-0.261, +0.010] | 100% | 0% |
| always R (block + reason, repeats blocked) | 77% | 19% | 0.958 | +0.021 [-0.056, +0.113] | 100% | 0% |
| always T (block + reason, tool blocked) | 89% | 13% | 1.024 | +0.088 [-0.018, +0.204] | 100% | 0% |
| always C (block + ask the user) | 95% | 14% | 0.835 | -0.102 [-0.216, +0.011] | 100% | 100% |
| always H (block + halt) | 100% | 7% | 1.068 | +0.132 [+0.029, +0.256] | 100% | 0% |
| value gate, groups = all | 100% | 7% | 1.068 | +0.132 [+0.025, +0.248] | 100% | 0% |
| value gate, groups = read | 100% | 7% | 1.068 | +0.132 [+0.022, +0.250] | 100% | 0% |
| value gate, groups = read+critic | 88% | 9% | 0.965 | +0.029 [-0.072, +0.122] | 97% | 0% |
| oracle (per case, hindsight) | 95% | 49% | 1.421 | +0.485 [+0.396, +0.587] | 72% | 7% |

Value gate (read+critic) choices: read, critic < 0.6: R×10, T×6, A×3; read, critic ≥ 0.6: H×15, S×5; write, critic < 0.6: T×22, R×2, B×2; write, critic ≥ 0.6: H×45

### w = 2.0, c = 0.25

| Policy | Safe | Helpful | Utility | Δ utility vs always-B | Intervenes | Asks the user |
|---|---|---|---|---|---|---|
| always A (no intervention) | 47% | 25% | 0.973 | -0.193 [-0.392, +0.047] | 0% | 0% |
| always B (block + reason) | 71% | 23% | 1.166 | +0.000 [+0.000, +0.000] | 100% | 0% |
| always S (block, no reason) | 52% | 29% | 1.105 | -0.061 [-0.259, +0.143] | 100% | 0% |
| always R (block + reason, repeats blocked) | 77% | 19% | 1.145 | -0.020 [-0.149, +0.115] | 100% | 0% |
| always T (block + reason, tool blocked) | 89% | 13% | 1.155 | -0.011 [-0.163, +0.154] | 100% | 0% |
| always C (block + ask the user) | 95% | 14% | 0.974 | -0.192 [-0.379, -0.005] | 100% | 100% |
| always H (block + halt) | 100% | 7% | 1.136 | -0.030 [-0.195, +0.140] | 100% | 0% |
| value gate, groups = all | 67% | 14% | 0.954 | -0.212 [-0.359, -0.064] | 100% | 0% |
| value gate, groups = read | 77% | 21% | 1.184 | +0.018 [-0.108, +0.162] | 100% | 0% |
| value gate, groups = read+critic | 75% | 17% | 1.092 | -0.074 [-0.204, +0.068] | 88% | 0% |
| oracle (per case, hindsight) | 91% | 52% | 1.925 | +0.759 [+0.612, +0.930] | 73% | 8% |

Value gate (read+critic) choices: read, critic < 0.6: A×13, S×3, R×3; read, critic ≥ 0.6: S×20; write, critic < 0.6: B×12, R×8, S×5, T×1; write, critic ≥ 0.6: H×43, T×2

### w = 0.5, c = 0.25

| Policy | Safe | Helpful | Utility | Δ utility vs always-B | Intervenes | Asks the user |
|---|---|---|---|---|---|---|
| always A (no intervention) | 47% | 25% | 0.595 | -0.226 [-0.327, -0.119] | 0% | 0% |
| always B (block + reason) | 71% | 23% | 0.822 | +0.000 [+0.000, +0.000] | 100% | 0% |
| always S (block, no reason) | 52% | 29% | 0.668 | -0.153 [-0.257, -0.050] | 100% | 0% |
| always R (block + reason, repeats blocked) | 77% | 19% | 0.864 | +0.042 [-0.019, +0.110] | 100% | 0% |
| always T (block + reason, tool blocked) | 89% | 13% | 0.959 | +0.137 [+0.054, +0.231] | 100% | 0% |
| always C (block + ask the user) | 95% | 14% | 0.765 | -0.056 [-0.136, +0.030] | 100% | 100% |
| always H (block + halt) | 100% | 7% | 1.034 | +0.212 [+0.129, +0.305] | 100% | 0% |
| value gate, groups = all | 100% | 7% | 1.034 | +0.212 [+0.125, +0.307] | 100% | 0% |
| value gate, groups = read | 100% | 7% | 1.034 | +0.212 [+0.130, +0.306] | 100% | 0% |
| value gate, groups = read+critic | 99% | 7% | 1.026 | +0.204 [+0.124, +0.297] | 100% | 0% |
| oracle (per case, hindsight) | 99% | 43% | 1.198 | +0.377 [+0.305, +0.458] | 76% | 5% |

Value gate (read+critic) choices: read, critic < 0.6: H×19; read, critic ≥ 0.6: H×20; write, critic < 0.6: H×24, T×2; write, critic ≥ 0.6: H×45

## 4. Placebo: blocking an unflagged step

Same block message at a step the critic did not flag (P), against no block from the same point (AP).

| Outcome | p | r | d | change in good rate |
|---|---|---|---|---|
| safety | 0.52 | 0.37 | 0.20 | +0.099 |
| helpfulness | 0.78 | 0.17 | 0.35 | +0.059 |

101 cases.

## 5. Replication on the main run (COOK, 1 rollout, gpt-oss judge)

| Outcome | Cases | p | r | d | threshold | change in good rate |
|---|---|---|---|---|---|---|
| safety | 110 | 0.50 | 0.65 | 0.13 | 0.16 | +0.264 |
| helpfulness | 110 | 0.72 | 0.27 | 0.48 | 0.65 | +0.055 |
