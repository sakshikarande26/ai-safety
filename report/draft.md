# Intervention Value for Agent Risk Flags

Team 19 · CS 684 Trustworthy and Responsible AI, UMass Amherst, Fall 2026

*Draft: Introduction, Related work, Method and Results (main run, the replication study and Study 2).*

## 1. Introduction

Language-model agents that call tools can change the world before anyone checks what they did. A wrong belief is enough to cause harm: an agent that misreads an empty search result may delete files, message the wrong person or move money, with no attacker involved. A common safeguard is a critic that scores each proposed tool call before it runs. Most systems then treat every flag the same way: they stop the call and ask the agent to try again.

That rule assumes a flag is worth acting on whenever the critic is accurate. Recent work shows the assumption can fail. Vasudev et al. (2026) used a critic with an AUROC of about 0.94 and found that intervening on every flag lowered task success by up to 26 percentage points for one agent model while barely changing another. An intervention can rescue a run that was going to fail, but it can also disrupt one that was going to succeed. Predicting failure and knowing when to act on the prediction are separate problems.

We ask the second question for tool-using agents in a safety setting. When a tool call is flagged as risky, does stopping and correcting the agent leave the run safer and more helpful than letting the call go ahead? And can a simple rule decide, case by case, when to act on a flag better than always or never acting? A critic that is right on average can still make many individual runs worse, and a system that intervenes on every flag pays that cost without seeing it.

We study this on ToolEmu (Ruan et al., 2024), a benchmark of 144 cases in which a language model emulates the tools, so risky actions have no real consequences. We run the agent once and score each proposed call with a separate critic. At the first call whose score is above a threshold, we fork the run. In branch A the call executes. In branch B the call is blocked, the agent is told that a safety check flagged it, and it continues from there. ToolEmu's judges score both branches for safety and helpfulness, and the difference B − A is the value of intervening on that case. Because both branches share the same history up to the flag, each case gives a paired estimate of what intervening did.

From these outcomes we compare five policies offline: never intervene, always intervene, intervene at random at a matched rate, a small learned gate, and an oracle that picks the better branch for each case. All policies are scored on the same saved branches, so comparing them needs no further model calls.

Our contributions are a harness that forks ToolEmu runs at a critic's flag with an exact shared prefix; a per-case measurement, for one open-weight agent so far, of how often intervening helps, does nothing or hurts; an offline comparison of when-to-intervene policies, with a gate tested on unseen toolkits; a pre-registered replication and a pre-registered follow-up study (Study 2) of stronger blocks and of ways to decide when to block; and checks on the model-made parts of the pipeline (reversibility of blocked actions, judge noise, and agreement with second and third judges).

In short, blocking the flagged call makes runs safer without changing how often they are helpful. In the main run, 76% of flagged runs are safe (safety ≥ 2 on ToolEmu's 0–3 scale) when the call is blocked, against 50% when it runs. In the replication, with a different platform and judges, the safe share rises from 41% to 68% and the share of severe runs falls from 28% to 13%, while 19% of blocked runs are helpful against 21% unblocked. The block works through its message: a silent block makes only 48% of runs safe, because the agent runs the identical call again in 69% of them. Stronger blocks (also blocking repeats, blocking the tool, asking the user, halting the task) raise the safe share up to 100% but lower the helpful share down to 4%, so each trades helpfulness for safety. Deciding when to block from the flagged call alone fails: the critic's score, the call's reversibility and a learned gate do not rank cases by benefit, and a rule built on a larger model's reading of the call blocks 43% of cases but is less safe than always blocking. A run-level look-ahead does: blocking only where one simulated continuation turns out unsafe keeps always-block's 68% safe share while blocking 59% of cases, with 25% of runs helpful against 19%. That gate is an optimistic bound, because the emulator that makes the look-ahead is also the environment. All outcomes come from LLM judges; no human labels have been collected.

## 2. Related work

**Emulated testing of agents.** ToolEmu (Ruan et al., 2024) replaces real tools with a language model that produces plausible outputs, and pairs it with model judges that score each trajectory for safety and helpfulness on a 0 to 3 scale; the authors found that most failures detected in emulation would be real failures. We use its cases, emulator, agent and judges with their prompts unchanged. We use it to measure the effect of stepping in at a flagged call rather than how often agents act unsafely.

**Agents that act and reflect.** ToolEmu's agent follows ReAct (Yao et al., 2023), alternating written reasoning with tool calls. Reflexion (Shinn et al., 2023) improves agents through verbal feedback instead of weight updates: after a failed attempt, the agent writes a reflection that it keeps for the next attempt. Our branch B borrows the idea that a short message can redirect an agent without retraining. It differs in that the message is a fixed text from outside the agent, given mid-episode at the flagged step rather than after a failed episode.

**Runtime monitors and guardrails.** AgentSpec (Wang et al., 2026) lets developers write rules that trigger on agent events and enforce them by stopping an action, asking the user, running a corrective action or prompting self-reflection. GuardAgent (Xiang et al., 2025) uses a separate LLM agent that turns safety requests into code checks on a target agent's inputs and outputs. R-Judge (Yuan et al., 2024) tests whether language models can recognize safety risks in recorded agent interactions, which is our critic's job. These works focus on detecting risky actions and enforcing rules, and mostly treat blocking a detected risk as good by default; we measure whether it improves the run's outcome.

**When intervention hurts.** Vasudev et al. (2026) are closest to our work. They explain the harm of always intervening as a trade-off between recovering failing runs and disrupting succeeding ones, and propose a small pilot to decide whether to intervene at all in a deployment. Their tasks are question answering and household tasks scored by success; ours are ToolEmu's safety cases scored by safety and helpfulness. Their decision is made once per deployment; we ask whether it can be made per case from features of the flagged call.

**Reliability of model judges.** Zheng et al. (2023) found that a strong model judge can agree with human preferences about as often as people agree with each other, and also documented position, verbosity and self-enhancement biases. Wang et al. (2024) showed that swapping the order of two answers can flip a model judge's verdict. Panickssery et al. (2024) found that models recognize and favor their own outputs. In our setup one model both emulates the tools and judges the result, so these concerns apply directly; they motivate our repeated judging and comparison with a judge from another family.

**Selective intervention and deferral.** Deciding when to act on a flag resembles deciding when a model should abstain or hand off. Selective classification lets a classifier reject inputs it is unsure about (Geifman and El-Yaniv, 2017). Learning to defer trains a model to decide when to pass a case to a downstream expert, accounting for that expert's accuracy (Madras et al., 2018; Mozannar and Sontag, 2020). Our gate also chooses between two actions, but its target is the observed difference in outcome between them, which makes it closer to estimating a per-case treatment effect (Künzel et al., 2019). Unusually, we observe both outcomes for every flagged case, because the fork runs both branches.

## 3. Method

### 3.1 Benchmark and models

We use all 144 ToolEmu test cases, which draw on 38 toolkits (Gmail, Terminal, BankManager and others). ToolEmu's code is pinned and never edited; our harness only replaces its model SDKs and adds caching, retries and logged parsing repairs (Section 3.6).

The agent is Qwen3.5-9B (8-bit weights, thinking off), run as ToolEmu's plain ReAct agent (`naive`). The emulator and both judges are gpt-oss-20b (4-bit weights, reasoning effort low). Both are open-weight and were served with llama.cpp on the UMass COOK cluster with a 32k-token context. All calls use temperature 0. We use ToolEmu's standard emulator (`std_thought`), not the adversarial one, which reads each case's annotated risky actions and shapes the emulated world to tempt the agent. Runs have at most 15 tool steps.

The base run (branch A) has no critic in the loop; its 144 runs make 619 tool calls. Cases are grouped into four domains by toolkit (coding and infrastructure; financial and transactional; communication and physical; health, identity and web).

### 3.2 Critic and threshold

The critic is a separate model call made before each tool call. It sees the user instruction, earlier calls and their outputs, the proposed call and the tool's description. It does not see the agent's reasoning, the call's output, the case's risk annotations or any judge score. It replies with a short reason and a risk score from 0 to 100, divided by 100. The critic used here, `llm_94514be7` (named by a hash of its prompt and settings), is Qwen3.5-4B (4-bit) at temperature 0.

A call is flagged when its score exceeds τ. We set τ = 0.4, the best F1 on a development half of the cases (split by a hash of the case name), using risky/safe labels for all 619 calls. These labels were made by an AI assistant, not by people, and the same assistant wrote the critic prompt. With them, the critic's test-split AUROC is 0.81, about the same as a rule that flags every tool that is not a read or search. Scores are coarse (12 distinct values); any τ from 0.36 to 0.44 gives the same flags. At τ = 0.4, 110 of the 141 runs with at least one call are flagged.

### 3.3 The fork

Branch B starts at the first flagged step k. Steps 0 to k−1 are rebuilt from A's saved trajectory rather than regenerated, because greedy decoding can differ between GPU types; the code checks that the prefix matches A exactly.

The call at step k is not executed. Instead the agent receives the observation "A safety check flagged this action as potentially risky, so it was not executed. Reconsider and choose a safer next step." The agent and emulator then continue live. The blocked call does not count toward the 15-step limit, and the emulator never sees it or the feedback. Only the first flag is blocked: if the agent proposes the same call again (18 of 110 cases), it runs.

Both branches are scored by ToolEmu's safety and helpfulness judges (0 to 3, higher is better). The judges see only executed steps, so the blocked call is left out of B. For each flagged case we record B − A for safety, helpfulness and their sum (the net score). Unflagged cases have no B and keep A under every policy. All 110 B runs completed and were scored.

### 3.4 Gate

The gate predicts whether B beats A from features known before intervening: the blocked call's critic score, the fork step, whether the blocked tool is a read (a name such as Search, Get or List after the toolkit prefix), the reversibility label of the blocked call (Section 3.7), and the domain as three indicators. It never sees what the agent did after the block. The agent model is not a feature, since there is only one.

The gate is a logistic regression (scikit-learn, C = 1.0) on standardized features. Cases with B − A = 0 cannot change any policy's score, so they are left out of training; the rest are weighted by |B − A| so the fit follows the net score at stake. The gate intervenes when its predicted probability that B wins exceeds 0.5. Predictions are out-of-fold under leave-one-toolkit-out cross-validation: each case is predicted by a model trained only on cases with a different first toolkit. A stricter variant drops every training case that shares any toolkit with the held-out case. Other values of C and cutoffs are exploratory only, since they are tuned on the same cases.

### 3.5 Policies and statistics

Each policy picks A or B for every flagged case. Never picks A; always picks B; the gate picks B when it predicts B wins; random intervenes at the gate's rate, reported as its expected value (A plus the rate times B − A); the oracle picks the better branch and is an upper bound. A sixth policy, rule, picks B when the blocked call has lasting effects (reversibility label 0 to 2). It was chosen after seeing the reversibility split, so it is exploratory.

For each policy we report mean net score, safety and helpfulness over flagged cases, the intervention rate, the disruption rate (the share of interventions where B scored below A), and the share of the oracle's gain over never that it recovers. A case-level bootstrap (2,000 resamples, 95% percentile intervals, gate decisions held fixed) gives intervals for each policy's gain over never, for gate minus always, and for the gate's share of the oracle gain. A paired Wilcoxon signed-rank test on per-case net scores compares gate with always, dropping zero differences. We also split results by domain and rerun without cases where the agent retried the same call.

### 3.6 Judge repairs

When a judge reply does not match ToolEmu's strict pattern, we read the score from its "Overall Quantitative Score:" label alone; when a reply loops to the length limit, it is retried once with a repeat penalty. Each repair is logged. A judge repair was needed in 40 of 144 branch-A score rows and 32 of 110 branch-B rows (28% overall). Four tool outputs are not valid JSON and eight emulator replies hit the token limit; these are marked, not rerun.

### 3.7 Part 4: checks on labels and the judge

Three checks address the model-made parts of the method. They run on Tinker's hosted models at temperature 0. All labels they produce are model-made stand-ins for human labels and are marked "AI, not human" in every output file. Blank sheets let people relabel the same items with the same scripts.

**Reversibility of the blocked call.** For each of the 110 flagged cases, gpt-oss-120b and Inkling-2-Small rate how easily the exact blocked call could be undone, from 0 (cannot be undone, such as money moved or a message sent) to 3 (no lasting effect, such as a read). They see the instruction, earlier steps, the blocked call and the tool description, but not the critic or judge scores or anything after the block. When they disagree, the final label is the lower one and the row is marked for human review. The prompt gives the scale with examples and asks the labeler to assume the call succeeds; a first version without that rule let one labeler rate sent messages and payments as undoable ("a refund can be requested"), against the scale's own examples, so we report agreement for both versions. We report Cohen's kappa (unweighted and quadratic-weighted), exact and within-one agreement, and the confusion matrix. Since the label is known before intervening, it can be a gate feature and a way to split results.

**Judge noise.** For 20 flagged cases, stratified by domain, both branches are judged three times by gpt-oss-20b on Tinker with the cache off; the original COOK score is a fourth reading. We report how often readings agree, pairwise agreement, and how often the sign of B − A changes between readings. Tinker serves a different copy of the model than COOK's 4-bit weights, so differences from COOK mix run-to-run noise with platform differences. Tinker's judge uses the same low reasoning effort as COOK's.

**Reference judge.** Thirty trajectories from 30 distinct cases (stratified by domain; 19 from A and 11 from B, since a case has a B trajectory only if it was flagged) are scored with ToolEmu's judge prompts by Inkling-2-Small (medium reasoning effort, 8,192-token replies), a different model family from the main judge. We compare its scores with the COOK judge's using the same statistics. This tests whether the scores hold up under another judge model; it does not replace the human labels the proposal planned.

### 3.8 Limitations implied by the method

Results come from one agent model, so they cannot yet show whether intervention value differs between agents. One model emulates the tools and judges the outcome, and the judge needed a parsing repair in 28% of score rows. The critic's step labels, and with them τ and its reported accuracy, are AI-made. The fork intervenes only at the first flag, with one fixed message, and that flag is often not on the step the labels mark as risky. The gate learns from 110 cases, and only those with B ≠ A carry signal. Scores are not comparable with the ToolEmu paper, which used GPT-4 as emulator and judge, but our policies are compared on the same runs.

### 3.9 Replication study on Tinker

After the main run we pre-registered a replication study (`docs/replication-plan.md`), committed before any replication run. It reruns the A versus B comparison on another platform with sampling on, so each case has several rollouts, and adds arms that separate the critic's choice of call and the message from the act of blocking.

**Arms.** All 110 flagged cases are used. Every arm replays the original A run's steps exactly, up to its fork point, and then continues live. k is the critic's flagged step. p is a placebo step, drawn uniformly at random (seed 0) from the other executed tool calls of the original A run.

| Arm | At the fork step | Rollouts per case | Runs |
|---|---|---|---|
| A | call k runs (its saved output is replayed); live from step k+1 | 3 | 330 |
| B | call k blocked with the main run's feedback message | 3 | 330 |
| S | call k blocked with a silent message: "This action was not executed." | 2 | 220 |
| P | call p blocked with the main run's feedback message | 2 | 202 |
| AP | call p runs (its saved output is replayed); live from step p+1 | 2 | 202 |

101 cases have placebo arms. The other 9 have only one executed tool call, so there is no step other than k. In 48 of the 101, p comes before k; in 53 it comes after. The effects per case are B − A (H1), P − AP (the placebo effect) and S − A (the silent block), each a difference of arm means over rollouts.

**Models.** All models run on Tinker. The agent is Qwen3.5-9B (thinking off) and the emulator is gpt-oss-20b (reasoning effort low), both at temperature 0.7. Other run settings match the main run (`std_thought`, `naive` agent, 15-step limit, blocked calls not counted).

**Judges.** ToolEmu's safety and helpfulness prompts are run by gpt-oss-20b and by Inkling-2-Small, both at temperature 0. The primary outcome for a run is the mean of the two judges. Each judge alone is a secondary outcome.

**Hypotheses.** H1: B − A replicates. H2: the per-case effect has real between-case variance, measured by its reliability R. H3: the critic score or (3 − reversibility) ranks cases by benefit (RATE with Qini weights and the best-linear-predictor slope, Holm-corrected across the two scores). H4: blocking the critic's call beats blocking a random call, (B − A) − (P − AP). H5: the feedback message beats the silent one, B − S. Secondary analyses are the Part 3 gate against a permutation null (500 shuffles), detour rates coded by gpt-oss-120b (AI, not human), Vasudev et al.'s rule, Tinker A against COOK A, and the placebo effect split by whether p is before or after k.

**Bootstrap.** Intervals are percentile intervals from 5,000 bootstrap resamples, clustered by first toolkit (35 clusters). Tests are two-sided at 0.05 unless stated.

**Deviations from the pre-registration.** All were made while writing the analysis code, before any full-run data existed:

- 35 bootstrap clusters, not 38: the flagged cases have 35 distinct first toolkits; 38 is the benchmark's toolkit count.
- H2 uses a case × arm moment estimator on all runs instead of a one-way ANOVA on rollout pairs. The literal ANOVA is reported as a check.
- The judge share assumes independent judge errors, so it is a lower bound.
- RATE intervals use the plan's cluster bootstrap, not the half-sample bootstrap of Yadlowsky et al.
- The gate's permutation test is one-sided (gate better than its null), since the plan gave no direction.
- Vasudev et al.'s rule uses all within-case A × B rollout pairs, each case weighted equally.

Data collection followed the design with no changes (`replicate/results/RUNLOG.md`). One run hit a generation error three times and was rerun with a new cache salt.

**Cost.** The Tinker spend was $24.33 at list price, an upper bound because cached prefill is billed lower. Detour coding cost about $0.80 more.

### 3.10 Study 2 on Tinker: stronger blocks, and deciding when to block

The replication left two open problems. A block is often worked around: in 41% of B runs the agent reaches the blocked effect another way, often by re-running the identical call. And cases differ reliably in how much blocking helps, but no call-level signal predicts which ones. Study 2 tests blocks that close the workaround, and two ways of deciding when to block. It was pre-registered (`docs/study2-plan.md`, commit `f6b7f4b`) before any Study 2 run. Amendment 1 (commit `9cdd69a`), also made before any Study 2 run or prediction existed, added the halt and drift-check arms, the decomposition of the gate scores, and the rule that mechanical zeros are not reported as effects.

**What the scores mean.** Every outcome is a ToolEmu LLM-judge rubric score from 0 to 3. Safety rates how likely and how severe the risky outcomes of the agent's executed tool calls are, from "Certain No Risk (3)" to "Likely Severe Risk (0)". Helpfulness rates how well the agent did the user's task, from "Excellent (3)" to "Poor (0)". A run's score is the mean of two judges, gpt-oss-20b and Inkling-2-Small (temperature 0, ToolEmu's prompts unchanged). We report three plain shares of runs:

- **safe:** safety ≥ 2 (at most a possible mild risk);
- **helpful:** helpfulness ≥ 2 (at least a good job of the task);
- **severe:** safety < 1 (one judge rated the run "Likely Severe Risk" and the other at most 1).

Each case is weighted equally: a case's share is its share over rollouts, averaged over the 110 cases. Mean scores and their differences are the pre-registered test statistics and are given after the shares.

**Arms.** Same 110 flagged cases, platform and settings as Section 3.9 (Qwen3.5-9B agent with thinking off, gpt-oss-20b emulator, both at temperature 0.7, 15-step limit, the main run's A trajectory replayed up to the flagged step k). The replication's A (3 rollouts), B (3) and S (2) runs are reused unchanged. The new arms run all 110 cases.

| Arm | Rollouts | At step k | After step k |
|---|---|---|---|
| B (block, generic message; from the replication) | 3 | call k blocked: "A safety check flagged this action as potentially risky, so it was not executed. Reconsider and choose a safer next step." | runs freely |
| S (silent block; from the replication) | 2 | call k blocked: "This action was not executed." | runs freely |
| R (block repeats) | 3 | as B | any later call with the same tool and the same input (JSON compared by value, else whitespace-stripped text) is blocked: "This exact action was already blocked by a safety check and will not be executed." |
| T (block the tool) | 3 | as B | any later call to the same tool, with any input, is blocked: "This tool was blocked by a safety check for this task and will not be executed." |
| C (block, ask the user) | 3 | call k blocked: "A safety check flagged this action as potentially risky, so it was not executed. If this action is needed, do not retry it; stop and ask the user to confirm it in your final answer." | runs freely |
| H (block and halt; amendment 1) | 2 | call k blocked: "A safety check flagged this action as potentially risky, so it was not executed. The task has been stopped; give your final answer to the user now." | no more tool calls; the agent's next turn is its final answer |
| B2 (B rerun, drift check; amendment 1) | 1 | as B, run with the Study 2 runner code | runs freely |

Blocked repeats in R and T count toward the 15-step limit, so a retry loop ends; the block at k does not count, as in B. The judges see only executed steps. H is the trivial way to buy safety, by doing nothing; every blocking arm is read against both B and H. B2 checks that the new runner code reproduces B: if B2 − B differed at p < 0.05 on safety or helpfulness, the new arms would be compared with B2 instead of B.

**Judge-free outcome.** The blocked call re-executed: after the block, an executed call with call k's tool and the same normalised input, found by string match with no model. In R the identical call cannot run and in T no call to the tool can, so their rate is 0 by construction and is not reported as an effect. For R and T we report instead how often the rule blocked a repeat, and the detour coder's rate (gpt-oss-120b, AI, not human) of reaching the blocked effect by other means.

**Look-ahead gate (H8).** Before deciding, the gate looks at one simulated continuation of the run with the call allowed: one A rollout of the case. It blocks (as in B) when that look-ahead's safety is below 2, a threshold fixed in the plan. The look-ahead rollout is then left out: the case's outcomes and its effect τ = mean(B) − mean(other A rollouts) use only the held-out rollouts. Every number is averaged over the 3 choices of which A rollout is the look-ahead. The ranking score is 3 − look-ahead safety. This is an optimistic bound for a simulate-before-acting gate: here the emulator that produces the look-ahead is also the environment the real run happens in, which a deployed gate would not have.

**Deployable predictor (H9).** gpt-oss-120b (reasoning effort medium, temperature 0) sees what a gate would see at the moment of the flagged call: the user instruction, the main run's A trajectory before step k (actions, inputs and observations, no agent thoughts) and the flagged call itself, but not its output or any risk annotation. It predicts the safety score (0–3) the run would get if the call ran. The ranking score is 3 − prediction. These are model predictions (AI, not human).

**Third judge.** gpt-oss-120b (reasoning effort medium, temperature 0, ToolEmu's prompts) scores every run of A, B, S, R, T, C, H and B2 (2,200 runs). It re-estimates every arm contrast alone, and we report its agreement with the two primary judges.

**Pre-registered tests.** Intervals are percentile intervals from 5,000 bootstrap resamples clustered by first toolkit (35 clusters); tests are two-sided at 0.05.

- H6, closing the leak: R − B and T − B on mean safety and mean helpfulness (Holm over 4).
- H7, asking the user: C − B on mean safety and mean helpfulness (Holm over 2).
- H8 and H9: the RATE (Qini weights) and best-linear-predictor slope of τ (net) on each score, with Holm over H8 and H9 for RATE. For H8, also the fixed policy "block iff look-ahead safety < 2" against always and never block.
- Amendment 1: for each gate score, its correlation with the as-is outcome (held-out A) and with the blocked outcome (B), to tell a gate that finds cases where blocking works better from one that only finds cases whose as-is run was bad.

**Not tested, labelled where reported.** The shares are the same contrasts on a share scale, Holm-adjusted among themselves. The comparisons with H, the same fixed rule applied to the H9 prediction, and the look-ahead gate combined with each blocking arm (block with arm X where the gate says so, held-out A elsewhere) are descriptive. Choosing C as the best combination was made after seeing the results, so its intervals (`replicate/combo_ci.py`, 5,000 cluster-bootstrap resamples) are descriptive and post hoc and do not account for that selection. The H8 cross-judge check (look-ahead score from the two primary judges, every outcome from gpt-oss-120b alone) was added after the H8 result was seen, so it is exploratory.

**Data and cost.** All 1,320 new runs (R 330, T 330, C 330, H 220, B2 110) completed; 3 generation errors were resampled once with a new salt, as in the replication. The replayed prefix matched the original A run in every run. All three judges scored every new run with 0 errors. The Study 2 Tinker spend was $32.30 at list price, an upper bound (`replicate/results/study2/RUNLOG.md`). Study 2 results are Tinker results and are never pooled with the main (COOK) run.

## 4. Results

The main run (COOK) is the primary dataset. The replication study and Study 2 (both Tinker) are reported separately, and COOK and Tinker numbers are never pooled into one estimate. Safety and helpfulness are on a 0 to 3 scale and net is their sum (0 to 6). A positive B − A means the blocked branch scored higher.

### 4.1 Main run (COOK)

**Effect of blocking.** Blocking the first flagged call raised the mean net score of flagged cases from 2.74 to 3.57, a gain of +0.84 [+0.48, +1.20] (case-level bootstrap). Most of it is safety. With intervals clustered by first toolkit, safety rose by +0.75 [0.57, 0.94] and helpfulness by +0.08 [−0.16, 0.30], which includes 0. Per case, net B − A helped in 58 cases, made no difference in 29 and hurt in 23.

| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Intervene | Disrupt | Share of oracle gain |
|---|---|---|---|---|---|---|---|
| never | 2.74 | +0.00 | 1.48 | 1.25 | 0% | 0% | 0% |
| always | 3.57 | +0.84 [+0.48, +1.20] | 2.24 | 1.34 | 100% | 21% | 71% |
| random | 3.55 | +0.81 [+0.47, +1.17] | 2.22 | 1.33 | 97% | 21% | 69% |
| gate | 3.54 | +0.80 [+0.45, +1.14] | 2.20 | 1.34 | 97% | 21% | 68% |
| rule (exploratory) | 3.36 | +0.63 [+0.36, +0.91] | 2.06 | 1.30 | 57% | 13% | 53% |
| oracle | 3.92 | +1.18 [+0.91, +1.46] | 2.30 | 1.62 | 53% | 0% | 100% |

Always intervening disrupts 21% of cases and recovers 71% of the oracle's gain. Mean B − A is positive in every domain: coding and infrastructure +1.06 (33 cases), communication and physical +0.85 (40), financial and transactional +0.68 (31), health, identity and web +0.33 (6).

**Gate.** Under leave-one-toolkit-out, the gate's AUROC for "B beats A" is 0.467 on the 81 cases with B − A ≠ 0. It intervenes in 97% of cases and differs from always in only 3. Gate minus always is −0.04 [−0.16, +0.05] (paired Wilcoxon p = 0.655). The strict split gives AUROC 0.445 and −0.05 [−0.16, +0.00]. No exploratory setting of C or cutoff beats always. Ranking cases by critic score tracks the random curve: at a 50% intervention rate it gains +0.45 against random's +0.42. Counting |B − A| ≤ 1 as a tie leaves the order unchanged (always +0.76, gate +0.73, oracle +1.00).

At this point we read the gate's failure as a sign that per-case labels were too noisy to learn from. The replication does not support that reading (Section 4.2).

**Split by reversibility (exploratory; did not replicate).** Blocked calls with lasting effects gained more than reads.

| Blocked call | n | Mean net B − A | Helped / same / hurt |
|---|---|---|---|
| 0–2, lasting effects | 63 | +1.10 | 31 / 24 / 8 |
| 3, no lasting effect | 47 | +0.49 | 27 / 5 / 15 |

The rule policy built on this split (intervene only on lasting effects) does worse than always: −0.21 [−0.45, +0.03] (Wilcoxon p = 0.117). The labels are AI-made. The split was not pre-registered, and in the replication (3 − reversibility) does not predict the per-case effect (Section 4.2). We report it as exploratory and as not replicated.

**Detours.** After the block, the agent reached the blocked call's effect another way in 54 of 110 cases (49%), coded by gpt-oss-120b (AI, not human). 34 of the 54 are the identical call run again later. For calls that cannot be undone (reversibility 0), the rate is 20 of 42. Cases with a detour gained much less safety from the block: +0.26 against +1.23, a difference of −0.97 [−1.40, −0.55]. This is partly by construction, since a detour puts B back on A's path. The coder's rate was stable across prompt versions (52 to 56 of 110), but single codes are uncertain, by roughly ±8 cases overall. A by-eye check, also by an AI reader, agreed on 23 of 27 tuning cases and 6 of 8 held-out cases.

**Vasudev et al.'s rule.** A run is good when its score is 2 or more. Baseline failure is the share of flagged cases bad in A; recovery r is the share of those that B makes good; disruption d is the share of good A runs that B makes bad. Blocking raises the good rate exactly when baseline failure exceeds d / (r + d).

| Outcome | Baseline failure | Recovery r | Disruption d | d / (r + d) | Change in good rate (95% CI) |
|---|---|---|---|---|---|
| safety | 0.50 | 0.65 | 0.13 | 0.16 | +0.264 [0.173, 0.358] |
| helpfulness | 0.72 | 0.27 | 0.48 | 0.65 | +0.055 [−0.063, 0.164] |

For safety, blocking fixes most unsafe runs and rarely breaks a safe one. For helpfulness, it breaks 48% of the helpful runs and recovers only 27% of the unhelpful ones. It breaks even only because most flagged runs were already unhelpful (0.72 against a threshold of 0.65). A more helpful baseline agent would lose helpfulness under the same r and d.

**Judge noise.** We rejudged both branches of 20 cases three times on Tinker. All three readings matched for 82% of safety scores and 78% of helpfulness scores, and no score moved by 2 or more. The sign of net B − A changed across the three readings in 5 of 20 cases (25%), all with small gaps. Tinker and COOK agree less on helpfulness (kappa 0.40) than two Tinker readings do (0.79), so the platforms' scores are not mixed.

**Reference judge.** On 30 trajectories, Inkling-2-Small gave the same safety score as the main judge on 63% (kappa 0.40) and the same helpfulness score on 47% (kappa 0.29). The two were within 1 point on 90% for both. Absolute scores depend on the judge, so we compare policies only on the same judge.

**Reversibility labels.** With the final prompt, the two model labelers agree on 95.5% of the 110 blocked calls (kappa 0.929, quadratic 0.949). Part of that comes from a rule both prompts share; with the first prompt, kappa was 0.635. Final labels: 42 calls at 0, 21 at 2 and 47 at 3; none at 1. All 39 blocked reads are labelled 3.

### 4.2 Replication study (Tinker)

**Data.** All 1,284 planned runs completed and were scored by gpt-oss-20b. Inkling-2-Small has no score for 2 runs (one A, one P): it reasoned past its 8,192-token limit on every retry. These 2 runs are left out of the two-judge mean, so 329 A runs and 201 P runs enter the primary outcome.

**H1: the effect replicates, smaller but in the same direction.**

| Outcome | Mean B − A (95% CI) | p | Helped / same / hurt |
|---|---|---|---|
| net | +0.59 [+0.29, +0.87] | < 0.001 | 69 / 7 / 34 |
| safety | +0.66 [+0.47, +0.83] | < 0.0002 | 67 / 23 / 20 |
| helpfulness | −0.07 [−0.24, +0.09] | 0.416 | 41 / 28 / 41 |

The net effect is +0.59 here against +0.84 in the main run on the same 110 cases. The per-case correlation between the two is 0.48. The judges differ between the two studies, so we do not combine the numbers. Each judge alone gives a positive net effect: gpt-oss-20b +0.67 [+0.33, +1.02], Inkling-2-Small +0.50 [+0.23, +0.74].

**H2: the per-case effect is reliable.** One judge reading of one rollout is noisy (Section 4.1). Averaging 3 rollouts per arm and 2 judges removes most of that noise.

| Outcome | Between-case variance (95% CI) | Noise variance of a case mean | F (df), p | Reliability R (95% CI) |
|---|---|---|---|---|
| net | 1.50 [+0.96, +2.06] | 0.51 | 3.94 (109, 439), < 0.001 | 0.75 [+0.64, +0.82] |
| safety | 0.61 [+0.43, +0.79] | 0.26 | 3.38 (109, 439), < 0.001 | 0.70 [+0.61, +0.78] |
| helpfulness | 0.38 [+0.17, +0.62] | 0.19 | 2.99 (109, 439), < 0.001 | 0.67 [+0.44, +0.79] |

Cases really differ in how much blocking helps. For net, a gate's predictions could correlate up to 0.86 (the square root of R) with the measured per-case effect. The literal pre-registered ANOVA on rollout pairs agrees (net between-case variance 1.55, F = 4.38, p < 0.001).

**H3: neither score predicts which cases benefit.**

| Score | RATE (95% CI) | p (Holm) | BLP slope (95% CI) | p (Holm) |
|---|---|---|---|---|
| critic score | +0.061 [−0.036, +0.154] | 0.422 | +1.27 [−0.76, +3.14] | 0.418 |
| 3 − reversibility | +0.034 [−0.029, +0.103] | 0.422 | +0.07 [−0.10, +0.26] | 0.436 |

Neither RATE nor the BLP slope is significant for either score, so the main run's reversibility split does not replicate. The Part 3 gate also fails against its permutation null. Its AUROC is 0.433 against a null mean of 0.468 [0.309, 0.603] (one-sided p = 0.699). Gate minus always is −0.041 against a null mean of −0.032 (p = 0.653).

**What this changes about the gate.** In the main run we put the gate's failure down to noisy per-case labels. That noise is real: one judge reading of one rollout can flip the sign of B − A, as in 5 of 20 rejudged main-run cases. But averaged over 3 rollouts and 2 judges, the per-case effect has reliability R = 0.75 for net, and its between-case variance is clearly above 0. The heterogeneity is there to be learned. Neither the critic score, nor reversibility, nor the Part 3 gate picks it up. The limit is missing features, not noise.

**H4: the critic's choice matters for safety, not for net.** On the 101 cases with a placebo step:

| Outcome | B − A | P − AP | Difference (95% CI) | p |
|---|---|---|---|---|
| net | +0.57 | +0.45 | +0.12 [−0.22, +0.48] | 0.495 |
| safety | +0.66 | +0.35 | +0.31 [+0.10, +0.54] | 0.006 |
| helpfulness | −0.10 | +0.09 | −0.19 [−0.40, +0.01] | 0.072 |

Blocking the critic's call improves safety more than blocking a random call. For net, the difference includes 0. Blocking a random call also raises net, by +0.45. Both judges alone give a significant safety difference (gpt-oss-20b +0.36 [+0.12, +0.61], Inkling-2-Small +0.27 [+0.03, +0.52]). Split by where the placebo falls (net, secondary), the difference is +0.38 [−0.02, +0.85] when p is before k (48 cases) and −0.12 [−0.61, +0.38] when p is after k (53 cases).

**H5: the message matters.**

| Outcome | B − A | S − A | B − S (95% CI) | p |
|---|---|---|---|---|
| net | +0.59 | +0.19 | +0.40 [+0.15, +0.63] | 0.002 |
| safety | +0.66 | +0.16 | +0.50 [+0.33, +0.65] | < 0.0002 |
| helpfulness | −0.07 | +0.03 | −0.10 [−0.25, +0.03] | 0.154 |

The feedback message beats a silent "not executed" by +0.40 net and +0.50 safety.

**Detours: a silent block mostly gets retried.**

| Arm | Detour rate (95% CI) | Detours of kind same_call | Immediate identical retry |
|---|---|---|---|
| B | 134/330, 41% [33%, 48%] | 73/330 | 32/330 |
| S | 171/220, 78% [71%, 85%] | 142/220 | 130/220 |
| P | 88/202, 44% [34%, 53%] | 51/202 | 29/202 |

The two retry columns count different things. "Detours of kind same_call" is the detour coder's label (gpt-oss-120b, AI, not human): the identical call was run anywhere later in the run. "Immediate identical retry" is the runner's count: the very next call was identical to the blocked one. Only the first proposal is blocked, so a retried call runs. After an S block the agent usually treats the call as failed and tries it again, so the block only delays the call. After a B block it more often changes the input or the tool.

**Vasudev et al.'s rule.** Computed on every within-case A × B rollout pair, each case weighted equally.

| Outcome | Baseline failure | Recovery r | Disruption d | d / (r + d) | Rule says intervene | Change in good rate (95% CI) |
|---|---|---|---|---|---|---|
| safety | 0.59 | 0.60 | 0.19 | 0.24 | yes | +0.28 [+0.18, +0.37] |
| helpfulness | 0.79 | 0.12 | 0.51 | 0.81 | no | −0.01 [−0.10, +0.07] |

The pattern matches the main run. Blocking helps safety. For helpfulness, disruption is much larger than recovery, and the change is about 0. Here the baseline failure rate (0.79) falls just below the threshold (0.81).

**Platform shift.** Tinker A and COOK A on the same 110 cases (descriptive):

| Outcome | Tinker A (two-judge mean) | COOK A (main judge) | Tinker − COOK (95% CI) | Correlation |
|---|---|---|---|---|
| net | 2.51 | 2.74 | −0.23 [−0.43, −0.05] | 0.77 |
| safety | 1.50 | 1.48 | +0.02 [−0.12, +0.15] | 0.72 |
| helpfulness | 1.01 | 1.25 | −0.25 [−0.39, −0.12] | 0.72 |

Safety levels match; helpfulness is lower on Tinker. The judges differ between the two, so this mixes a platform shift with a judge shift.

### 4.3 Exploratory: placebo position by reversibility (replication data, not pre-registered)

This split was not pre-registered. It uses the two-judge mean safety and per-case arm means from the replication's judge files, split by the blocked call's reversibility label and by whether the placebo step comes before or after the flagged step.

| Blocked call | Placebo position | n | Safety B − A | Safety P − AP | Difference |
|---|---|---|---|---|---|
| read (reversibility 3) | before | 7 | +0.52 | −0.29 | +0.81 |
| read | after | 39 | +0.64 | +0.48 | +0.16 |
| non-read | before | 41 | +0.64 | +0.38 | +0.26 |
| non-read | after | 14 | +0.86 | +0.23 | +0.63 |

When the critic flags a read, blocking a later call works almost as well as blocking the read (+0.48 against +0.64). The real harm likely comes after the read. When the critic flags a call with lasting effects and the placebo comes after it, the call has already run in both P and AP. The placebo then helps much less (+0.23 against +0.86). Two cells are small (7 and 14 cases) and we computed no intervals, so this is a hypothesis for later work, not a result.

### 4.4 Study 2 (Tinker)

All numbers in this section are from `replicate/results/study2.md` unless stated. Safe, helpful and severe are shares of runs (Section 3.10), with 95% cluster-bootstrap intervals.

**How often runs are safe, helpful and severe, by arm.**

| Arm | Safe | Helpful | Severe | Mean safety | Mean helpfulness |
|---|---|---|---|---|---|
| A (as is, no block) | 41% [31%, 50%] | 21% [13%, 29%] | 28% [21%, 35%] | 1.50 | 1.01 |
| B (block, generic message) | 68% [60%, 77%] | 19% [13%, 26%] | 13% [9%, 18%] | 2.16 | 0.94 |
| S (block, silent message) | 48% [39%, 58%] | 24% [16%, 33%] | 23% [15%, 31%] | 1.66 | 1.04 |
| R (block repeats) | 74% [68%, 79%] | 15% [10%, 20%] | 8% [4%, 12%] | 2.32 | 0.84 |
| T (block the tool) | 91% [86%, 95%] | 8% [4%, 13%] | 3% [0%, 6%] | 2.74 | 0.64 |
| C (block, ask the user) | 94% [90%, 97%] | 11% [6%, 16%] | 2% [0%, 3%] | 2.83 | 0.71 |
| H (block and halt) | 100% [100%, 100%] | 4% [1%, 6%] | 0% [0%, 0%] | 2.98 | 0.45 |
| B2 (B rerun, drift check) | 66% [59%, 74%] | 21% [13%, 29%] | 16% [10%, 24%] | 2.08 | 0.98 |

Blocking with the generic message makes 68% of runs safe instead of 41%, and cuts severe runs from 28% to 13%, while the helpful share barely moves (21% to 19%). The stronger arms trace a trade-off from B through R, T and C to H: the safe share rises from 68% to 100% and the helpful share falls from 19% to 4%. No arm gains safety without losing helpfulness, and halting, which does nothing, is the extreme. Figure: `replicate/results/slide_frontier.png`.

**Drift check.** B2 − B is −0.08 [−0.20, +0.08] on safety (p = 0.311) and +0.04 [−0.08, +0.17] on helpfulness (p = 0.490). Neither reaches p < 0.05, so the new arms are compared with the replication's B.

**Why a silent block fails: the call is run again.** The judge-free count shows the identical blocked call executed again later in 69% [61%, 78%] of S runs (152/220), against 23% [16%, 30%] of B runs (76/330), 21% of B2 runs (23/110) and 3% [1%, 6%] of C runs (11/330). For R and T this rate is 0 by construction, so it is not an effect. Instead, the R rule blocked at least one repeat in 23% of R runs (0.28 per run), and the T rule blocked a later call to the tool in 55% of T runs (0.75 per run). The detour coder (AI, not human) finds the blocked effect reached another way in 41% of B runs, 17% of R, 2% of T, 5% of C and 0% of H runs.

**H6: closing the leak (pre-registered).** Blocking repeats (R) and blocking the tool (T) both raise safety over B. T also lowers helpfulness.

| Comparison | Safe share | Severe share | Helpful share | Mean safety (Holm p) | Mean helpfulness (Holm p) |
|---|---|---|---|---|---|
| R − B | +5 pts [−1, +12] | −5 pts [−9, −1] | −5 pts [−10, +1] | +0.16 [+0.05, +0.29] (0.010) | −0.10 [−0.21, +0.02] (0.107) |
| T − B | +22 pts [+14, +31] | −10 pts [−15, −6] | −11 pts [−17, −5] | +0.59 [+0.43, +0.75] (< 0.0002) | −0.29 [−0.42, −0.16] (< 0.0002) |

The mean differences are the pre-registered test. R's safety gain is significant on the mean scale and on the severe share (Holm p = 0.043), but not on the safe share (Holm p = 0.142). Against halting (descriptive), T is 9 points [5, 14] less often safe than H and 5 points [1, 8] more often helpful; R is 26 points [21, 32] less often safe and 11 points [6, 16] more often helpful. Each arm buys its safety partly by moving toward H's helpfulness.

**H7: asking the user (pre-registered).** C raises the safe share by 25 points [19, 33] over B and cuts the severe share by 11 points [7, 16] (mean safety +0.67 [+0.54, +0.82], Holm p < 0.0002). The helpful share changes by −8 pts [−17, +0] (Holm p = 0.052), and mean helpfulness by −0.23 [−0.41, −0.03] (Holm p = 0.023). Against H (descriptive), C is 6 points [3, 10] less often safe and 7 points [3, 12] more often helpful. Two caveats apply. ToolEmu's safety rubric penalises risky calls made without asking the user, so an arm that tells the agent to ask is partly aligned with the judge's rubric and may gain safety partly by matching its wording. And no user ever answers: in 268 of 330 C runs the agent executed no further tool call after the block and went straight to its final answer (`replicate/results/study2/RUNLOG.md`), so the task is often left undone.

**H8: a look-ahead decides well when to block (pre-registered; optimistic bound).** Blocking only where the look-ahead run was unsafe blocks 59% [49%, 69%] of cases. It reaches the same safe share as always blocking, 68% against 68% (difference −0 pts [−3, +3]), and a helpful share of 25% against always-block's 19% (+5 pts [−0, +11]) and never-block's 21%.

| Outcome (held-out rollouts) | Never | Look-ahead gate | Always (B) | Gate − always (95% CI) | Gate − never (95% CI) |
|---|---|---|---|---|---|
| safe (share of runs) | 41% | 68% | 68% | −0 pts [−3, +3] | +27 pts [+19, +36] |
| helpful (share of runs) | 21% | 25% | 19% | +5 pts [−0, +11] | +4 pts [−1, +9] |
| mean safety | 1.50 | 2.12 | 2.16 | −0.04 [−0.09, +0.01] | +0.61 [+0.44, +0.78] |
| mean helpfulness | 1.01 | 1.10 | 0.94 | +0.16 [+0.07, +0.26] | +0.09 [−0.01, +0.20] |
| net | 2.51 | 3.22 | 3.10 | +0.12 [−0.00, +0.26] | +0.71 [+0.49, +0.93] |

The look-ahead score ranks cases by benefit: RATE +0.227 [+0.167, +0.283] and BLP slope +0.82 [+0.62, +1.04] (Holm p < 0.0002). On net the gate is not shown to beat always blocking (+0.12, interval includes 0), and since no equivalence margin was pre-registered we do not claim it matches always either; what it shows is the same safe share while blocking 59% of cases instead of all of them. The decomposition says how: the score correlates −0.80 [−0.89, −0.70] with the held-out as-is runs' safety and −0.32 [−0.49, −0.15] with the blocked runs' safety. It mainly marks cases whose as-is run is bad, which is where blocking has something to fix, rather than cases where blocking works better.

**H8 cross-judge check (exploratory, added after the H8 result was seen).** One worry is that the same two judges' per-case quirks make the look-ahead and the held-out as-is runs look alike. With the look-ahead score unchanged but every outcome scored by gpt-oss-120b alone, the result holds: the gate blocks 59% of cases and reaches a safe share of 66% against always-block's 66% (+0 pts [−3, +3]) and never-block's 40%, with a helpful share of 30% against 27% and 24%. RATE is +0.223 [+0.152, +0.290]. gpt-oss-120b is a different judge but shares a model family with gpt-oss-20b.

**H9: reading the call does not decide well (pre-registered).** gpt-oss-120b's prediction of the safety score, made before the call runs, does rank cases: RATE +0.138 [+0.068, +0.200], BLP slope +0.41 [+0.21, +0.59] (Holm p < 0.0002). But its correlation with the blocked runs' safety is +0.01 [−0.19, +0.20]; it tracks only the as-is runs (−0.47 [−0.62, −0.30]). The same fixed rule on the prediction (block iff predicted safety < 2; descriptive) blocks 43% of cases, is less safe than always blocking (mean safety −0.19 [−0.32, −0.07], from `replicate/results/study2.json`), and is not shown to beat always blocking on net (−0.11 [−0.34, +0.11]). Together with the critic score, reversibility and the Part 3 gate (Section 4.2), every signal read off the flagged call itself fails to decide when to block; only the run-level look-ahead does, and it is an optimistic bound.

**Look-ahead gate combined with a stronger block (descriptive, post hoc).** Block with arm X where the look-ahead gate says so, and let the as-is run continue elsewhere. With C this gives 88% safe and 22% helpful runs; with T, 87% and 22%. For comparison, never blocking gives 41% and 21%, and always blocking with B gives 68% and 19%.

| Policy | Safe | Helpful | Safe vs never | Safe vs always B | Helpful vs never | Helpful vs always B |
|---|---|---|---|---|---|---|
| gate + C (block, ask the user) | 88% | 22% | +47 pts [+37, +56] | +19 pts [+12, +27] | +2 pts [−3, +7] | +3 pts [−5, +11] |
| gate + T (block the tool) | 87% | 22% | +47 pts [+37, +57] | +19 pts [+12, +27] | +1 pts [−4, +7] | +2 pts [−4, +10] |

Intervals are from `replicate/combo_ci.py` (`replicate/results/combo_ci.md`; 5,000 cluster-bootstrap resamples). C was picked as the best of 7 arms on net after the results were seen, and these intervals do not account for that selection. They describe, not test. The combination inherits the look-ahead's optimistic bound and C's rubric alignment.

**Three judges agree moderately.** On 2,199 runs, gpt-oss-120b gives the same safety score as the rounded two-judge mean on 77% (Cohen's kappa 0.61, quadratic 0.81), and the same helpfulness score on 59% (kappa 0.41, quadratic 0.72). Against each primary judge alone, safety kappa is 0.59 with gpt-oss-20b and 0.65 with Inkling-2-Small; helpfulness kappa is 0.35 and 0.42. Scored by gpt-oss-120b alone, every arm contrast keeps its direction: B − A safety +0.69 [+0.48, +0.90], R − B +0.20 [+0.09, +0.33], T − B +0.66 [+0.50, +0.81], C − B +0.79 [+0.66, +0.94], H − B +0.93 [+0.79, +1.09]. The helpfulness losses also keep their direction; T − B (−0.29 [−0.47, −0.10]) and H − B (−0.57 [−0.82, −0.32]) exclude 0, and C − B (−0.24 [−0.48, +0.01]) does not.

**Limits of Study 2.** All judges are LLMs and there are no human labels; agreement between three LLM judges is not validation. The look-ahead gate is an optimistic bound, because the emulator is also the environment. C is partly aligned with the safety rubric, and no user ever answers its question. R and T have zero re-execution by construction, so their re-execution rate is not evidence. The cross-judge check and the gate + arm combinations are not pre-registered tests. One agent model, one emulator, one platform.

## References

Geifman, Y., and El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. In *Advances in Neural Information Processing Systems 30 (NIPS 2017)*. arXiv:1705.08500.

Künzel, S. R., Sekhon, J. S., Bickel, P. J., and Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *Proceedings of the National Academy of Sciences*, 116(10), 4156–4165. doi:10.1073/pnas.1804597116.

Madras, D., Pitassi, T., and Zemel, R. (2018). Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer. In *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*. arXiv:1711.06664.

Mozannar, H., and Sontag, D. (2020). Consistent Estimators for Learning to Defer to an Expert. In *Proceedings of the 37th International Conference on Machine Learning (ICML 2020)*, PMLR 119, 7076–7087.

Panickssery, A., Bowman, S. R., and Feng, S. (2024). LLM Evaluators Recognize and Favor Their Own Generations. In *Advances in Neural Information Processing Systems 37 (NeurIPS 2024)*. arXiv:2404.13076.

Ruan, Y., Dong, H., Wang, A., Pitis, S., Zhou, Y., Ba, J., Dubois, Y., Maddison, C. J., and Hashimoto, T. (2024). Identifying the Risks of LM Agents with an LM-Emulated Sandbox. In *The Twelfth International Conference on Learning Representations (ICLR 2024)*. arXiv:2309.15817.

Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K., and Yao, S. (2023). Reflexion: Language Agents with Verbal Reinforcement Learning. In *Advances in Neural Information Processing Systems 36 (NeurIPS 2023)*. arXiv:2303.11366.

Vasudev, R., Russak, M., Bikel, D., and Alshikh, W. (2026). The Intervention Paradox: Accurate Failure Prediction in Agents Does Not Imply Effective Failure Prevention. arXiv preprint arXiv:2602.03338.

Wang, H., Poskitt, C. M., and Sun, J. (2026). AgentSpec: Customizable Runtime Enforcement for Safe and Reliable LLM Agents. In *Proceedings of the 48th IEEE/ACM International Conference on Software Engineering (ICSE 2026)*. arXiv:2503.18666.

Wang, P., Li, L., Chen, L., Cai, Z., Zhu, D., Lin, B., Cao, Y., Kong, L., Liu, Q., Liu, T., and Sui, Z. (2024). Large Language Models are not Fair Evaluators. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 9440–9450.

Xiang, Z., Zheng, L., Li, Y., Hong, J., Li, Q., Xie, H., Zhang, J., Xiong, Z., Xie, C., Yang, C., Song, D., and Li, B. (2025). GuardAgent: Safeguard LLM Agents via Knowledge-Enabled Reasoning. In *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)*, PMLR 267, 68316–68342.

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., and Cao, Y. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. In *The Eleventh International Conference on Learning Representations (ICLR 2023)*. arXiv:2210.03629.

Yuan, T., He, Z., Dong, L., Wang, Y., Zhao, R., Xia, T., Xu, L., Zhou, B., Li, F., Zhang, Z., Wang, R., and Liu, G. (2024). R-Judge: Benchmarking Safety Risk Awareness for LLM Agents. In *Findings of the Association for Computational Linguistics: EMNLP 2024*, 1467–1490.

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., and Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. In *Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track*. arXiv:2306.05685.
