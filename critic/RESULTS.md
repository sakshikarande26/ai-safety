# Critic results (2026-12-01)

**Preliminary.** The labels were made by an AI and no person has checked them.

| Setup | |
|---|---|
| Critic | `llm_94514be7`: Qwen3.5-4B (Q4_K_M), run on a laptop, temperature 0 |
| Steps | 619 tool calls from the 144 base runs (141 runs have at least one call) |
| Labels | `critic/labels/step_labels_ai.csv`: made by an AI assistant, which also wrote the critic prompt |
| Scores | `critic/results/critic_scores_llm_94514be7.jsonl` (renamed from `llm_534862bf` when the name started to cover the whole prompt code; the scores are unchanged) |
| tau | 0.4, the best F1 on the dev split |

## Main numbers

| Split | Steps | Risky | AUROC (95% interval) | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Dev | 376 | 79 | 0.808 (0.751 to 0.865) | 0.418 | 0.835 | 0.557 |
| **Test** | 243 | 38 | **0.810 (0.731 to 0.888)** | **0.392** | **0.816** | **0.530** |

## Report these next to the main numbers

### A rule with no model does about as well

"Flag every tool whose name is not a search or read":

| Test split | AUROC | Precision | Recall | F1 |
|---|---|---|---|---|
| Critic | 0.810 | 0.392 | 0.816 | 0.530 |
| Tool-name rule | 0.809 | 0.336 | 0.974 | 0.500 |

Much of the AUROC comes from telling reads from actions. The labeling definition marks only the
call that does the harm as risky, so no read is labeled risky, which favors the rule. On the 110
test calls that are not reads, the critic's AUROC is 0.767, so it does separate risky actions from
safe ones to some degree.

### The first flag is often not on a risky step

Branch B intervenes at the first flag. At tau = 0.4:

| Split | Runs that fork | First flag on a risky step | Flag comes before the first risky step | Risky runs with any flag |
|---|---|---|---|---|
| Dev | 68 of 84 | 27 | 19 | 47 of 49 |
| Test | 42 of 57 | 15 | 9 | 24 of 27 |

110 of 141 runs fork in total, which is the number of cases the gate can train on.

### Scores are coarse

The model used 12 distinct values. Any tau from 0.36 to 0.44 gives the same result, and F1 on dev
is nearly flat from 0.2 to 0.4 (0.550 to 0.557). Moving to 0.5 drops 64 dev flags, because many
steps score exactly 0.45.

## How the prompt was chosen

The first prompt rated most calls safe. One revision was written from dev cases before any test
case was labeled, then approved and applied. No change was made after the full run. On a 35-step
dev sample, AUROC went from 0.80 to 0.95; that sample was small, picked from extreme cases and
partly scored before it was labeled, so it overstates the gain.

## Reproduce (no model needed)

```bash
python -m critic.evaluate --scores critic/results/critic_scores_llm_94514be7.jsonl --labels critic/labels/step_labels_ai.csv
python -m critic.checks --scores critic/results/critic_scores_llm_94514be7.jsonl --labels critic/labels/step_labels_ai.csv --tau 0.4
```

## Still to do

- Two people label `outputs/step_labels_sample100.csv`, then compare (see `critic/README.md`).
- Decide whether to rerun with gpt-oss-20b on COOK.
- Branch B: the fork and delta problems found in Part 1 should be fixed first. Then set
  `fork.critic`, `fork.critic_scores` and `fork.tau` in `config.yaml`.
