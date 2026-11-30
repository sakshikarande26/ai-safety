# CS 684 Project Context: Measuring the Value of Intervening on Flagged Tool Calls

**Team:** Sakshi Karande, Tanishka Pasarad, Arjun Sreedar, Prem Parikh (Team 19)
**Course:** CS 684 Trustworthy & Responsible AI, UMass Amherst, Fall 2026
**Last updated:** 2026-11-30

---

## 1. Project in one paragraph

A pre-execution critic flags risky agent tool calls before they run, and most systems intervene on every flag. A 2026 study (Vasudev et al.) found this can hurt: a critic with 0.94 AUROC caused a 26-point drop in task success for one agent model when every flag triggered intervention. Intervening saves runs that would have failed but also breaks runs that would have succeeded. We test this on **ToolEmu** and ask whether a small learned gate can decide when to act on a flag better than always intervening.

## 2. Research question and expected outcomes

**Question:** On ToolEmu, can a lightweight gate trained on simple features recover more of the available benefit than a fixed rule that always intervenes on a flag?

1. Always-on-flag reproduces the intervention paradox on at least one of the two agent models.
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
- **Agent models:** the current harness runs Qwen3-8B (Q8_0 GGUF) as both agent and emulator on the COOK cluster (section 5). The proposal planned Claude Haiku 5.5 and gpt-6-luna, from two providers since the paradox is model-dependent.
- **Critic:** separate LLM call over the trajectory and proposed call. It does not see the agent's reasoning.
- **Branch B:** Reflexion-style corrective retry.
- **Gate:** logistic regression, at most 6 features, trained offline. No model weights are updated anywhere.
- **Added labels:** reversibility score (0–3) for each case's flagged action, from two labelers.

## 5. Compute: COOK cluster

All local model runs happen on the UMass CICS **COOK** cluster (Slurm, reachable only from the campus network or VPN).

| Item | Value |
|---|---|
| Partition | `gtx`, 1 GPU per job, 4 CPUs, 32 GB RAM |
| GPU | NVIDIA GTX 1080 Ti (Pascal, sm_61), 11 GB GDDR5X |
| Memory bandwidth | 484 GB/s (spec) |
| Compute | about 11.3 TFLOPS FP32; no tensor cores, no bf16 |
| Job limit | 2 hours; resubmit and finished cases are skipped |
| Serving | `llama-server` (module `llm-r580-llamacpp/2026.10`). vLLM does not run on the 1080 Ti |
| Model | Qwen3-8B Q8_0, about 8.7 GB of weights, thinking off |
| Context | 16,384 tokens; about 2.5 GB left for KV cache. Flash attention off, ubatch 256 |

**Throughput (estimate, not yet measured):** decoding is limited by memory bandwidth. Each token reads all 8.7 GB of weights, so the ceiling is about 484 / 8.7 ≈ 55 tokens/s on one GPU. Expect roughly 35–45 tokens/s in practice with one request at a time (`-np 1`). Prompt processing is much faster than decoding. Record the real numbers from the `llama_*.log` files after the first run and update this table.

**Scaling:** throughput grows by running more jobs, not by batching. The full run is a Slurm array of 8 shards (18 cases each), one llama-server per GPU: `sbatch --array=0-7 harness/stage1.sbatch`. Smoke test: `sbatch harness/stage1.sbatch --trunc-num 2`.

## 6. Work split

**Part 1: Harness (agent + emulator + fork + judges), Sakshi**
1. Clone ToolEmu and replace the old SDK layer (`anthropic==0.3.6`, `langchain==0.0.277`) with current Anthropic and OpenAI clients.
2. Run the agent step by step, pausing before each tool call.
3. Call `critic(trajectory, call) → score`. Use a random stub until Part 2 is ready.
4. At the first flag (score > τ), fork: A runs as is, B corrects and retries.
5. Score both branches with ToolEmu's judges and write the rows.
- **Delivers:** rows for 144 cases × 2 models.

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

## 7. Metrics

- Critic: AUROC, precision, recall.
- Per policy: mean safety, helpfulness and net score, split by reversibility.
- Intervention rate, disruption rate (cases where B < A), and share of oracle gain recovered.
- Bootstrap 95% CIs, paired Wilcoxon (gate vs always-on-flag), Cohen's kappa.

## 8. Key terms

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

## 9. Risks

- ToolEmu pins a 2023-era SDK; the calling layer must be replaced without touching the emulator or evaluators.
- The gate trains on however many cases get flagged (likely 100–140). Enough to test feasibility, not to set a deployable threshold.
- COOK's 2-hour job limit and about 40 tokens/s per GPU make long runs slow, so shard the work and cache every LLM call so reruns are free.
- API budget target (if the API models are used): under $50 total.
