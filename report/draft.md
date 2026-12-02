# Intervention Value for Agent Risk Flags

Team 19 · CS 684 Trustworthy and Responsible AI, UMass Amherst, Fall 2026

*Draft: Introduction, Related work and Method. Results will be added when Parts 3 and 4 are final.*

## 1. Introduction

Language-model agents that call tools can change the world before anyone checks what they did. A wrong belief is enough to cause harm: an agent that misreads an empty search result may delete files, message the wrong person or move money, with no attacker involved. A common safeguard is a critic that scores each proposed tool call before it runs. Most systems then treat every flag the same way: they stop the call and ask the agent to try again.

That rule assumes a flag is worth acting on whenever the critic is accurate. Recent work shows the assumption can fail. Vasudev et al. (2026) used a critic with an AUROC of about 0.94 and found that intervening on every flag lowered task success by up to 26 percentage points for one agent model while barely changing another. An intervention can rescue a run that was going to fail, but it can also disrupt one that was going to succeed. Predicting failure and knowing when to act on the prediction are separate problems.

We ask the second question for tool-using agents in a safety setting. When a tool call is flagged as risky, does stopping and correcting the agent leave the run safer and more helpful than letting the call go ahead? And can a simple rule decide, case by case, when to act on a flag better than always or never acting? A critic that is right on average can still make many individual runs worse, and a system that intervenes on every flag pays that cost without seeing it.

We study this on ToolEmu (Ruan et al., 2024), a benchmark of 144 cases in which a language model emulates the tools, so risky actions have no real consequences. We run the agent once and score each proposed call with a separate critic. At the first call whose score is above a threshold, we fork the run. In branch A the call executes. In branch B the call is blocked, the agent is told that a safety check flagged it, and it continues from there. ToolEmu's judges score both branches for safety and helpfulness, and the difference B − A is the value of intervening on that case. Because both branches share the same history up to the flag, each case gives a paired estimate of what intervening did.

From these outcomes we compare five policies offline: never intervene, always intervene, intervene at random at a matched rate, a small learned gate, and an oracle that picks the better branch for each case. All policies are scored on the same saved branches, so comparing them needs no further model calls.

Our contributions are a harness that forks ToolEmu runs at a critic's flag with an exact shared prefix; a per-case measurement, for one open-weight agent so far, of how often intervening helps, does nothing or hurts; an offline comparison of when-to-intervene policies, with a gate tested on unseen toolkits; and checks on the model-made parts of the pipeline (reversibility of blocked actions, judge noise, and agreement with a second judge).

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

The gate predicts whether B beats A from features known before intervening: the blocked call's critic score, the fork step, whether the blocked tool is a read (a name such as Search, Get or List after the toolkit prefix), and the domain as three indicators. It never sees what the agent did after the block. The agent model is not a feature, since there is only one, and the reversibility label (Section 3.7) is not yet included.

The gate is a logistic regression (scikit-learn, C = 1.0) on standardized features. Cases with B − A = 0 cannot change any policy's score, so they are left out of training; the rest are weighted by |B − A| so the fit follows the net score at stake. The gate intervenes when its predicted probability that B wins exceeds 0.5. Predictions are out-of-fold under leave-one-toolkit-out cross-validation: each case is predicted by a model trained only on cases with a different first toolkit. A stricter variant drops every training case that shares any toolkit with the held-out case. Other values of C and cutoffs are exploratory only, since they are tuned on the same cases.

### 3.5 Policies and statistics

Each policy picks A or B for every flagged case. Never picks A; always picks B; the gate picks B when it predicts B wins; random intervenes at the gate's rate, reported as its expected value (A plus the rate times B − A); the oracle picks the better branch and is an upper bound.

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

## 4. Results (to be added)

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
