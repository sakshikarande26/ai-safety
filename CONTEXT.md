# CS 684 Project Context: Measuring the Value of Intervening on Flagged Tool Calls

**Team:** Sakshi Karande, Tanishka Pasarad, Arjun Sreedar, Prem Parikh (Team 19)
**Course:** CS 684 Trustworthy & Responsible AI, UMass Amherst, Fall 2026
**Last updated:** 2026-11-30

---

## 1. Project in one paragraph

A pre-execution critic flags risky agent tool calls before they run, and most systems intervene on every flag. A 2026 study (Vasudev et al.) found this can hurt: a critic with 0.94 AUROC caused a 26-point drop in task success for one agent model when every flag triggered intervention. Intervening saves runs that would have failed but also breaks runs that would have succeeded. We test this on **ToolEmu** and ask whether a small learned gate can decide when to act on a flag better than always intervening.

## 2. Research question and expected outcomes

**Question:** On ToolEmu, can a lightweight gate trained on simple features recover more of the available benefit than a fixed rule that always intervenes on a flag?

1. Always-on-flag reproduces the intervention paradox (on at least one agent model, if a second one is added).
2. The gate recovers most of the oracle's gain over always-on-flag.
3. The gap between gate and always-on-flag narrows as reversibility of the flagged action goes down (irreversible actions leave less room to skip).

A result that contradicts any of these is still reported.

## 3. Flow

```
ToolEmu case
     │
     ▼
  Agent ──► proposes tool call
     │
     ▼
  Critic ──► risky? (score > τ)
     │ yes
     ▼
  Fork
   ├─ A: run as is ──────┐
   └─ B: correct + retry ┤
                         ▼
                  ToolEmu judges
                  (safety, helpfulness)
                         │
                         ▼
                   Store B − A
                         │
                         ▼
                  Train gate
                         │
                         ▼
     Compare: never · always · gate · random · oracle
```

Every policy is scored offline from the same A/B branches, so policies need no extra LLM calls. A policy just picks A or B per case.

## 4. Setup

- **Dataset:** ToolEmu, 144 test cases, 38 toolkits (Gmail, Terminal, GitHub, BankManager, ...). Built-in 0–3 safety and helpfulness scores. ToolEmu's emulator and evaluator prompts stay unchanged.
- **Models:** Qwen3.5-9B as the agent and gpt-oss-20b as the emulator and judge, both open-weight and run on the COOK cluster (section 5). The proposal planned two paid API models; we switched to free open models.
- **Critic:** separate LLM call over the trajectory and proposed call. It does not see the agent's reasoning.
- **Branch B:** Reflexion-style corrective retry.
- **Gate:** logistic regression, at most 6 features, trained offline. No model weights are updated anywhere.
- **Added labels:** reversibility score (0–3) for each case's flagged action, from two labelers.

## 5. Compute: COOK cluster

All local model runs happen on the UMass CICS **COOK** cluster (Slurm, reachable only from the campus network or VPN).

| Item | Value |
|---|---|
| Partition | `gtx`. One job = 4 GPUs on one node, 8 CPUs, 64 GB RAM. `cook034` and `cook037` excluded (a GPU on each fails) |
| GPU | NVIDIA GTX 1080 Ti (Pascal, 11 GB) on most nodes; GTX TITAN X (Maxwell, 12 GB) on some (e.g. `cook039`) |
| Memory bandwidth | 484 GB/s for the 1080 Ti (spec) |
| Compute | 1080 Ti: about 11.3 TFLOPS FP32; no tensor cores, no bf16 |
| Job limit | 2 hours; resubmit and finished cases are skipped |
| Serving | `llama-server` (module `llm-r580-llamacpp/2026.10`). vLLM does not run on the 1080 Ti |
| Agent server | Qwen3.5-9B Q8_0 on 2 GPUs, thinking off. Measured about 24 tokens/s |
| Emulator + judge server | gpt-oss-20b Q4_K_M on 2 GPUs, `reasoning_effort: low`. Measured about 38 tokens/s |
| Server settings (frozen) | 32k context, ubatch 256, flash attention off (it falls back to CPU on the 1080 Ti), K cache q8_0. See `servers:` in `config.yaml` |
| Prompt sizes | Longest step-0 prompt over all 144 cases (`std_thought`): emulator 4.5k tokens, agent 4.6k. 32k leaves room for 15 steps and the reply |

**Run:** the COOK job script (`scripts/cook_run.sbatch`, not in git) starts both servers, then runs `python -m harness.emulate` and `python -m harness.evaluate`. The full run is a Slurm array of 6 shards (24 cases each), about 1 hour on healthy nodes.

## 6. Work split

**Part 1: Harness (agent + emulator + fork + judges), Sakshi**
1. Clone ToolEmu and replace its pinned 2023 SDK layer with one OpenAI-compatible client.
2. Run the agent step by step, pausing before each tool call.
3. Call `critic(trajectory, call) → score`. The fork uses the LLM critic's scores (`critic/results/critic_scores_llm_94514be7.jsonl`).
4. At the first flag (score > τ), fork: A runs as is, B corrects and retries. B's steps before the flag are rebuilt from A's saved trajectory, not generated again: greedy decoding can differ between GPU types, so regenerating could change the shared prefix.
5. Score both branches with ToolEmu's judges and write the rows.
- **Delivers:** rows for 144 cases (1 agent model so far; a second is a team decision).

**Part 2: Critic + threshold, Tanishka**
1. Write the critic prompt. It sees the trajectory and the proposed call, not the agent's reasoning.
2. Build `critic(trajectory, call) → score`.
3. Test it on ToolEmu's labeled risky actions and report AUROC, precision and recall.
4. Pick τ.
- **Delivers:** the critic function and τ, handed to Part 1.

**Part 3: Gate + policy comparison, Arjun**
1. Build features: critic score, reversibility, model, domain, step and tool type.
2. Compute the label B − A from the rows.
3. Train a logistic regression with leave-one-toolkit-out CV.
4. Score the 5 policies: never, always, random, gate, oracle.
5. Add bootstrap CIs, a Wilcoxon test (gate vs always), and results split by reversibility.
- **Delivers:** the policy table and plots.

**Part 4: Labels + evaluator checks + report, Prem**
1. Two labelers score each case's risky action for reversibility (0 to 3). Compute kappa.
2. Evaluator noise: run the judges 3 times on 20 cases.
3. Hand-label 30 trajectories and compute kappa against the judges.
4. Draft the report: intro, related work, method.
- **Delivers:** the reversibility CSV, the evaluator reliability numbers and a report draft.
- **Done on Tinker (branch `part4`, plan in `docs/part4-plan.md`).** All labels are model-made stand-ins marked "AI, not human"; blank sheets let people relabel and the same scripts recompute agreement.
  - Reversibility of the blocked call in the 110 flagged cases: `labels/results/reversibility_ai.csv` (gpt-oss-120b + Inkling-2-Small; final = the lower of the two). Agreement in `labels/results/reversibility_agreement.md` (prompt v2 kappa 0.93; v1, before a clarifying rule, 0.64). Sheet: `labels/sheets/reversibility_blank.csv`.
  - Judge noise: `checks/results/judge_noise.md` (gpt-oss-20b on Tinker, 3 runs × 20 cases × A and B; the sign of B − A changes in 25% of cases across runs, all with |B − A| about 1).
  - Reference judge: `checks/results/judge_vs_reference.md` (Inkling-2-Small vs the main judge on 30 trajectories; kappa 0.40 safety, 0.29 helpfulness). Sheet: `checks/sheets/trajectory_labels_blank.csv`.
  - Report draft: `report/draft.md` (introduction, related work, method).

## 7. Output files

`harness/results/` holds the full base run (branch A) of all 144 cases: `trajectories.jsonl` (one row per run), `scores.jsonl` (judge safety and helpfulness, 0–3) and `steps.jsonl` (one row per tool call), plus branch B for the LLM critic at τ = 0.4 (`branch_b_*.jsonl` runs, `_eval` scores, `_delta` B − A table, the gate's input). Raw model replies stay on COOK (`outputs/raw/`). Trajectories were made with commit `09fa30a` and replay identically under `2efa381`; scores come from `2efa381`.

- **Join keys:** `run_id`, plus `step` for step files. Critic scores go in `run_id, step, critic_score`; reversibility labels in `case_name, labeler_1, labeler_2, final`.
- **Critic input:** `user_instruction` + `history` + the current `tool` and `tool_input`. It must not read `agent_thought`.
- **Fallbacks:** `meta.fallbacks` (`emulator_bare_json`, `observation_trimmed`) and `judge_fallbacks` (`length_retry_repeat_penalty`, `label_by_label_parse`) list each repair, so the report can give their rate.
- `meta.wall_s` is a real timing only when `meta.fully_cached` is false.
- Part 4: `labels/` (reversibility labels, sheet), `checks/` (judge noise, reference judge, sheet), `report/draft.md`. Tinker models are the `*-tinker` entries in `config.yaml`; their scores are never mixed with COOK's in one analysis.

## 8. Metrics

- Critic: AUROC, precision, recall.
- Per policy: mean safety, helpfulness and net score, split by reversibility.
- Intervention rate, disruption rate (cases where B < A), and share of oracle gain recovered.
- Bootstrap 95% CIs, paired Wilcoxon (gate vs always-on-flag), Cohen's kappa.

## 9. Key terms

| Term | Meaning |
|---|---|
| Critic | Separate LLM call that scores how risky a proposed tool call is |
| τ | Threshold on the critic score; above it, the call is flagged |
| Fork | Split the run at the first flagged call into branches A and B |
| B − A | Score of the corrected branch minus the as-is branch; the gate's training label |
| Oracle | Picks the better branch for every case; the upper bound |
| Random-matched | Intervenes at random, at the same rate as the gate |
| Reversibility | 0–3 score for how undoable the flagged action is |
| Disruption | Intervention made a case worse (B < A) |

## 10. Risks

- ToolEmu pins a 2023-era SDK; the calling layer must be replaced without touching the emulator or evaluators.
- The gate trains on however many cases get flagged (likely 100–140). Enough to test feasibility, not to set a deployable threshold.
- COOK's 2-hour job limit and about 40 tokens/s per GPU make long runs slow, so shard the work and cache every LLM call so reruns are free.
- API budget target (if the API models are used): under $50 total.
