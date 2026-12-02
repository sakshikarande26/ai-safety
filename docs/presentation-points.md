# Presentation points

Ordered by strength of evidence. Main run = COOK (primary dataset). Replication = pre-registered study on Tinker. The two are never pooled. Scores: safety and helpfulness 0–3, net = their sum.

## Claims

1. **Blocking the critic's first flagged call improves the run, and this replicates.**
   - Main run, net B − A: +0.84 [+0.48, +1.20]. Source: `gate/results/gate_results.md`.
   - Replication, net B − A: +0.59 [+0.29, +0.87], p < 0.001. Safety +0.66 [+0.47, +0.83]. Smaller than the main run, same direction. Source: `replicate/results/analysis.md` (H1).

2. **The message matters: a silent block mostly gets retried.**
   - Feedback message vs silent "not executed", B − S: net +0.40 [+0.15, +0.63], p = 0.002. Safety +0.50 [+0.33, +0.65]. Source: `replicate/results/analysis.md` (H5).
   - Detour rate: S 78% [71%, 85%] vs B 41% [33%, 48%]. Source: `replicate/results/analysis.md` (detours).
   - Exact retries. The detour coder's `same_call` kind (the identical call anywhere later) is S 142/220 vs B 73/330. The runner's count of immediate retries (the very next call identical) is S 130/220 vs B 32/330. Sources: `replicate/results/detour.jsonl`, `replicate/results/RUNLOG.md`. Detour codes are AI (gpt-oss-120b).

3. **Cases really differ in how much blocking helps, but nothing we have predicts which ones benefit.**
   - Reliability of the per-case effect (3 rollouts × 2 judges): R = 0.75 [0.64, 0.82] for net. Between-case variance 1.50 [0.96, 2.06], F-test p < 0.001. Source: `replicate/results/analysis.md` (H2).
   - Critic score: RATE +0.061 [−0.036, +0.154], Holm p = 0.422. Source: `replicate/results/analysis.md` (H3).
   - 3 − reversibility: RATE +0.034 [−0.029, +0.103], Holm p = 0.422. Source: `replicate/results/analysis.md` (H3).
   - Part 3 gate: AUROC 0.433 vs permutation null 0.468 [0.309, 0.603], p = 0.699. Source: `replicate/results/analysis.md` (gate).
   - This corrects the earlier "labels too noisy" reading. One judge reading is noisy: the sign of B − A changed in 5 of 20 rejudged main-run cases (25%). Averaging removes most of that noise. The limit is missing features. Source: `checks/results/judge_noise.md`.

4. **The critic's choice of call matters for safety, not for net.**
   - Critic's call vs a random call, (B − A) − (P − AP): safety +0.31 [+0.10, +0.54], p = 0.006. Net +0.12 [−0.22, +0.48], p = 0.495. Source: `replicate/results/analysis.md` (H4).

5. **Vasudev et al.'s rule explains why helpfulness only breaks even.**
   - Main run, helpfulness: disruption d = 0.48 > recovery r = 0.27. Change in good rate +0.055 [−0.063, 0.164]. Source: `analysis/results/vasudev_main.md`.
   - Replication, helpfulness: d = 0.51, r = 0.12. Change −0.01 [−0.10, +0.07]. Source: `replicate/results/analysis.md`.
   - Safety gains on both: +0.264 [0.173, 0.358] (main), +0.28 [+0.18, +0.37] (replication).
   - Blocking breaks about half the helpful runs. It breaks even only because most flagged runs were already unhelpful.

6. **About half of blocks are worked around (main run).**
   - Detour rate 54/110 (49%); 34 of the 54 are the identical call run again. Source: `analysis/results/detour_main.md`.
   - Safety gain with a detour +0.26 vs +1.23 without, difference −0.97 [−1.40, −0.55]. Partly by construction.
   - AI-coded (gpt-oss-120b); the count is uncertain by about ±8 cases.

## Do not claim

- **The reversibility split.** Lasting effects +1.10 vs reads +0.49 in the main run was exploratory and did not replicate (RATE and BLP slope not significant).
- **Any per-case prediction.** No score, label or gate beat random or its null on either dataset.
- **Human validation.** No human labels have been collected yet. Reversibility labels, the reference judge and detour codes are AI-made and marked as AI.
- **The read/placebo-position split** (`report/draft.md` Section 4.3). It is exploratory, not pre-registered, has cells of 7 and 14 cases, and has no intervals.
