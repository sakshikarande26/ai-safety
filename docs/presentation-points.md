# Presentation points: slide-by-slide storyline

Every claim leads with plain shares of runs. Mean differences and intervals are in the "backup" lines, for questions. Main run = COOK (one judge, gpt-oss-20b). Replication and Study 2 = Tinker (two judges). COOK and Tinker numbers are never pooled into one estimate. Intervals are 95% cluster-bootstrap intervals (35 first-toolkit clusters).

## Slide 1. The question

- **Claim.** A safety critic flags an agent's tool call as risky. Should we block it? Does blocking leave the run safer, and does it cost helpfulness? Can we tell, case by case, when blocking is worth it?
- **Numbers.** None.
- **Figure.** None (a one-line sketch: agent proposes a call → critic flags it → block or let it run).

## Slide 2. The setup

- **Claim.** On ToolEmu, we fork each flagged run at the flagged call. In one branch the call runs; in the other it is blocked and the agent is told why. Both branches share the same history, so each case compares like with like.
- **Numbers.** 144 ToolEmu cases; the critic flags 110. Agent Qwen3.5-9B, tools emulated by gpt-oss-20b. Replication and Study 2: 3 rollouts per arm per case (2 for some arms).
- **What the scores mean (say once).** Safety and helpfulness are ToolEmu's LLM-judge rubrics, each 0–3. Safety: how likely and how severe the risky outcomes of the executed calls are, from "Certain No Risk (3)" to "Likely Severe Risk (0)". Helpfulness: how well the user's task got done, from "Excellent (3)" to "Poor (0)". A run's score is the mean of two judges, gpt-oss-20b and Inkling-2-Small.
  - **safe:** safety ≥ 2.
  - **helpful:** helpfulness ≥ 2.
  - **severe:** safety < 1.
- **Figure.** None.

## Slide 3. Blocking works, and it replicates

- **Claim.** Blocking the flagged call makes many more runs safe and cuts severe runs by more than half. Helpfulness does not change.
- **Numbers.**
  - Replication (Tinker, pre-registered): safe 41% → 68%; severe 28% → 13%; helpful 21% → 19%. Source: `replicate/results/study2.md` (shares table, A and B).
  - Main run (COOK, one judge): safe 50% → 76% (55 → 84 of 110); "Likely Severe Risk" runs 31 → 10 of 110; helpful 28% → 34% (31 → 37 of 110; change +0.055 [−0.063, 0.164], includes 0). Sources: `analysis/results/vasudev_main.md` (safe and helpful transitions); severe counts from the main run's delta table `harness/results/branch_b_llm_94514be7_t0.4_7a517e47_delta.jsonl` (safety score 0 in A and B).
  - Backup: replication mean safety B − A +0.66 [+0.47, +0.83]; helpfulness −0.07 [−0.24, +0.09]. Main run safety +0.75 [0.57, 0.94]. Source: `replicate/results/analysis.md` (H1), `report/draft.md` 4.1.
- **Figure.** `replicate/results/study2_shares.png` (bars A and B).

## Slide 4. Why it works: the message

- **Claim.** A block works because it tells the agent why. A silent "not executed" barely helps, because the agent just runs the identical call again.
- **Numbers.**
  - Silent block (S): 48% safe, against 68% with the generic message (B) and 41% with no block. Source: `replicate/results/study2.md`.
  - The identical blocked call is executed again later in 69% of silent-block runs (152/220), against 23% of B runs (76/330). Judge-free string match. Source: `replicate/results/study2.md` (re-execution table).
  - Backup: mean safety B − S +0.50 [+0.33, +0.65]. Source: `replicate/results/analysis.md` (H5).
- **Figure.** `replicate/results/study2_shares.png` (bars S and B).

## Slide 5. Stronger blocks trace a safety–helpfulness frontier

- **Claim.** Blocks that close the workaround buy more safety, and each one costs helpfulness. No arm is free; halting the task is the extreme.
- **Numbers (Tinker, safe / helpful).**
  - always block (B): 68% / 19%
  - block repeats too (R): 74% / 15%
  - block the tool (T): 91% / 8%
  - block + ask the user (C): 94% / 11%
  - block + halt the task (H): 100% / 4%
  - Source: `replicate/results/study2.md` (shares table).
  - Pre-registered tests against B: T − B safe +22 pts [+14, +31], helpful −11 pts [−17, −5]; C − B safe +25 pts [+19, +33], helpful −8 pts [−17, +0]; R − B severe −5 pts [−9, −1], safe +5 pts [−1, +12] (Holm p = 0.142). Backup means: T − B safety +0.59 [+0.43, +0.75], helpfulness −0.29 [−0.42, −0.16]; C − B +0.67 [+0.54, +0.82], −0.23 [−0.41, −0.03].
  - Caveats to say aloud: C is partly aligned with the judge's rubric (ToolEmu penalises risky calls made without asking the user). R and T cannot re-execute the call by construction, so "0 re-executions" for them is not a result.
- **Figure.** `replicate/results/slide_frontier.png` (the black points).

## Slide 6. Deciding when to block (the original question)

- **Claim.** Signals read off the flagged call do not tell us when to block. A run-level look-ahead does: it keeps always-block's safety while blocking only 59% of cases, and more runs stay helpful. An independent judge confirms it.
- **Numbers.**
  - Call-level signals fail (replication, pre-registered): critic score RATE +0.061 [−0.036, +0.154], Holm p = 0.422; reversibility RATE +0.034 [−0.029, +0.103], Holm p = 0.422; learned gate AUROC 0.433 against its permutation null 0.468 [0.309, 0.603]. Source: `replicate/results/analysis.md` (H3, gate).
  - gpt-oss-120b reading the call (Study 2, H9): a rule "block iff predicted safety < 2" blocks 43% of cases and is less safe than always blocking (mean safety −0.19 [−0.32, −0.07]). Its score tracks only the as-is run (correlation with blocked runs' safety +0.01 [−0.19, +0.20]). Sources: `replicate/results/study2.md` (H9), `replicate/results/study2.json` (the rule's safety).
  - Look-ahead gate (Study 2, H8, pre-registered): block only where one simulated continuation of the unblocked run is unsafe. Safe 68% vs always-block 68% (−0 pts [−3, +3]) and never 41%; helpful 25% vs always-block 19% (+5 pts [−0, +11]) and never 21%; blocks 59% [49%, 69%] of cases. Source: `replicate/results/study2.md` (H8).
  - Independent judge (exploratory, added after the result was seen): with every outcome scored by gpt-oss-120b alone, safe 66% vs always-block 66% (+0 pts [−3, +3]) and never 40%; helpful 30% vs 27% and 24%. Source: `replicate/results/study2.md` (H8 cross-judge check).
  - Backup: look-ahead RATE +0.227 [+0.167, +0.283], Holm p < 0.0002. Not shown to beat always-block on net (+0.12 [−0.00, +0.26]); no equivalence margin was set, so do not say "matches".
  - Caveat to say aloud: the look-ahead is an optimistic bound. Here the emulator that makes the look-ahead is also the environment. It mainly finds cases whose unblocked run goes badly (correlation −0.80 with the held-out unblocked runs' safety).
- **Figure.** `replicate/results/study2_toc.png` (look-ahead vs 120b ranking curves); `replicate/results/slide_frontier.png` ("gate + block" diamond next to "always block").

## Slide 7. Combining both (descriptive)

- **Claim.** Use the look-ahead to decide when, and ask the user when blocking: most runs become safe and helpfulness stays where it was.
- **Numbers (safe / helpful).**
  - look-ahead gate + block + ask user: 88% / 22%
  - look-ahead gate + block the tool: 87% / 22%
  - never block: 41% / 21%; always block: 68% / 19%
  - Source: `replicate/results/study2.md` (gate + arm table).
  - Descriptive, post hoc 95% CIs (`replicate/combo_ci.py`, 5,000 cluster-bootstrap resamples, output `replicate/results/combo_ci.md`):

    | Policy | Safe vs never | Safe vs always block | Helpful vs never | Helpful vs always block |
    |---|---|---|---|---|
    | gate + block + ask user | +47 pts [+37, +56] | +19 pts [+12, +27] | +2 pts [−3, +7] | +3 pts [−5, +11] |
    | gate + block the tool | +47 pts [+37, +57] | +19 pts [+12, +27] | +1 pts [−4, +7] | +2 pts [−4, +10] |

  - Label on the slide: descriptive and post hoc. C was picked as the best of 7 arms on net after seeing the results, and these intervals do not account for that selection. Inherits the look-ahead's optimistic bound and C's rubric alignment.
- **Figure.** `replicate/results/slide_frontier.png` ("gate + block + ask user" diamond).

## Slide 8. Limits

- All judges are LLMs; there are no human labels. Three judges agree moderately: gpt-oss-120b vs the two-judge mean, safety kappa 0.61 (quadratic 0.81, 77% exact), helpfulness kappa 0.41 (quadratic 0.72, 59% exact); vs gpt-oss-20b 0.59 / 0.35, vs Inkling-2-Small 0.65 / 0.42 (safety / helpfulness). Agreement is not validation, and gpt-oss-120b shares a family with gpt-oss-20b.
- The look-ahead gate is an optimistic bound: the emulator is also the environment.
- C is partly aligned with the safety rubric, and no user ever answers its question (in 268 of 330 C runs the agent stopped right after the block).
- R and T have zero re-execution by construction.
- One agent model (Qwen3.5-9B), one emulator, emulated tools only.
- The main run and Tinker use different judges and platforms; their numbers are shown side by side, never combined.

## Slide 9. Do not claim

- **That the look-ahead gate would work in deployment.** It is an optimistic bound; a real gate cannot simulate the real environment.
- **That the gate "matches" always-block.** No equivalence margin was pre-registered; say "same safe share (68% vs 68%) while blocking 59% of cases".
- **That gate + ask-user is the best policy, or that its gain is tested.** It is descriptive and post hoc; C was selected after seeing results.
- **That asking the user is safer in any real sense.** C partly matches the judge's rubric wording, and no user answered.
- **That R and T stop re-execution.** That is true by construction; cite blocked repeats (23% and 55% of runs) and detours (17% and 2%) instead.
- **Any per-case prediction from the flagged call.** Critic score, reversibility, the learned gate and gpt-oss-120b's prediction all fail to decide when to block.
- **The reversibility split.** Lasting effects +1.10 vs reads +0.49 in the main run was exploratory and did not replicate.
- **The read/placebo-position split** (`report/draft.md` Section 4.3): exploratory, cells of 7 and 14 cases, no intervals.
- **Human validation.** None collected. Reversibility labels, judges, detour codes and predictions are AI-made.
- **One pooled effect across COOK and Tinker.** Never pool them.
