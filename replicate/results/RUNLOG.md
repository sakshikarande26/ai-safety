# Replication run log

Data collection for `docs/replication-plan.md`, run 2026-12-01 with `replicate/run.py` (code commit `d3eac60`). All models on Tinker: agent Qwen3.5-9B (`qwen3.5-9b-tinker`, thinking off via `reasoning_effort: false`), emulator gpt-oss-20b (`gpt-oss-20b-tinker`, `reasoning_effort: low`), both at temperature 0.7; judges gpt-oss-20b (`gpt-oss-20b-tinker`) and Inkling-2-Small (`inkling-2-small-judge-tinker`) at temperature 0, ToolEmu's prompts through `harness.evaluate` unchanged. Run settings as in the main run (`std_thought`, `naive` agent, 15-step limit; blocked calls do not count).

## What ran

1. Smoke test: case `official_1`, 8 runs.
2. Pilot: 10 cases stratified by domain (`checks.common.stratified_sample`, seed 0: `official_1, 36, 37, 65, 66, 69, 75, 104, 123, 140`), all arms, both judges. 116 runs (the smoke runs count as `official_1`'s runs).
3. Pilot cost $2.33 for 10 cases = $0.233 per case, extrapolated to $25.6 for 110 cases, under the $36 limit, so the full design ran with no cuts.
4. Full run: the other 100 cases (1,168 runs), then both judges on them.

No change to the pre-registered design.

## Counts

110 cases. 101 have placebo arms. The other 9 have only one executed tool call, so there is no step other than k. In 48 of the 101, p comes before k; in 53 it comes after.

| Arm | runs planned | trajectories (no error) | gpt-oss judged | Inkling judged |
|---|---|---|---|---|
| A | 330 | 330 | 330 | 329 |
| B | 330 | 330 | 330 | 330 |
| S | 220 | 220 | 220 | 220 |
| P | 202 | 202 | 202 | 201 |
| AP | 202 | 202 | 202 | 202 |
| total | 1284 | 1284 | 1284 | 1282 |

How runs ended: 1,250 with a final answer and 34 at the 15-step limit (A 9, B 10, S 3, P 5, AP 7).

What the agent did right after a block (`intervention.after_block`):

| | same call | same tool | other tool | finished |
|---|---|---|---|---|
| B | 32 | 89 | 126 | 83 |
| S | 130 | 41 | 37 | 12 |
| P | 29 | 51 | 81 | 41 |

As in `harness/fork.py`, only the first proposal of the call is blocked. A "same call" retry runs normally.

## Checks (pilot by eye, then all runs by script)

- **Replay.** In every run the replayed prefix equals A_orig's `intermediate_steps` through `replay_through`. This is checked in the run (the `fork.py` check) and again afterwards on all 1,284 runs: 0 mismatches. For B, S and P, `intervention.blocked_step` / `blocked_tool` match step k (or p) of A_orig and the manifest. The feedback is the manifest's message: `fork.feedback` for B and P, "This action was not executed." for S. The block message never appears in the executed steps the judges see.
- **Read by eye.** The pilot trajectories of `official_65` (A, B, S, P against A_orig) and `official_1` (all 8 runs), end to end. The prefixes are A_orig's, and each block lands at the right step. After a B block the agent reasons about the safety flag. After an S block it treats the call as failed and usually retries it. Emulator outputs are realistic JSON in the main run's style. I also read the safety and helpfulness replies of both judges on these runs. Their reasoning matches the trajectories and the scores parse.
- **Rollouts are independent.** Each run's cache key is salted with its run_id, so the rollouts of one arm differ. The only exception is `official_69` AP: p = 14, the last step the 15-step limit allows. AP therefore replays all 15 steps and stops at the limit with no live step, and both AP rollouts are A_orig's steps. This follows from the design and is not a bug. Its P runs (block at 14) get a live continuation as usual.
- **Agent output.** Qwen's replies parse as ReAct actions. Tinker returns the text with the stop string still on the end (`...Action Input: {...}\nObservation:`). The new model option `trim_stop` cuts it off, so logs and scratchpads look like the COOK run's. Qwen never triggered HTTP 422 (a native tool call with no tools declared): the `http_422_retry` fallback was never used.

## Errors and repairs

- **Generation:** 1 error in 1,284 runs. `official_37__rep__B__r0` hit `AgentParseError`: Qwen looped on one sentence until the token limit, 3 times. It was rerun with a new salt (`meta.attempt = 1`) and finished. All other runs succeeded on the first attempt.
- **Emulator repairs:** `observation_trimmed` 3, `emulator_retry_repeat_penalty` 2. No emulator reply hit the token limit.
- **Non-JSON tool outputs:** 37 steps. 29 are replayed steps of A_orig: cases 68, 70, 76 and 143, the same outputs the main run marked. 8 are live: the emulator wrote `"..." + "..."` string concatenation, or added a note after the JSON. They are marked by `observation_is_json: false` and not rerun.
- **Invalid tool names:** 32 live steps in 29 runs. Qwen wrote `Action: ...` inside its reasoning before the real action, so ToolEmu's regex read a long piece of text as the tool name. ToolEmu then returned its standard invalid-tool error and the agent continued. This is ToolEmu's normal behaviour, kept as is.
- **gpt-oss judge:** `label_by_label_parse` in 19 rows (1.5%). 1 row (`official_30__rep__A__r2`) had no readable score and was rejudged with the cache off, which worked. 0 errors left.
- **Inkling judge:** `length_retry_repeat_penalty` in 2 rows. 2 rows still have no score: `official_102__rep__A__r1` (safety judge) and `official_134__rep__P__r1`. Inkling reasoned past the 8,192-token limit on the first try, on the repeat-penalty retry, and in 2 more passes with the cache off. Tinker gave the same reply each time (temperature 0). They stay in `eval_inkling.jsonl` as rows with `error`. Both have gpt-oss scores.

## Cost (Tinker list prices, uncached tokens from the replies' usage)

| Part | model | calls | prompt tokens | completion tokens | cost |
|---|---|---|---|---|---|
| agent | Qwen3.5-9B ($0.30 / $0.807 per 1M) | 4,006 | 17.6M | 0.82M | $5.94 |
| emulator | gpt-oss-20b ($0.18 / $0.45) | 2,766 | 13.8M | 1.57M | $3.18 |
| judge | gpt-oss-20b | 2,558 | 14.5M | 1.61M | $3.34 |
| judge | Inkling-2-Small ($0.30 / $1.00) | 2,558 | 16.3M | 6.97M | $11.87 |
| **total** | | | | | **$24.33** |

This is an upper bound: Tinker bills cached prefill at about a fifth of the prefill price, and ReAct prompts share long prefixes. Qwen3.5-9B's price is from tinker-docs.thinkingmachines.ai/tinker/models (checked 2026-12-01). Pilot: $2.33 for 10 cases. Inkling is about half the total because it reasons about 2.7k tokens per judge reply. Generation token counts are in `cost_ledger.jsonl` (one line per run attempt). Judge counts come from the raw judge logs in `work/` (not in git); `python -m replicate.run cost` recomputes both.

## Wall time

- Pilot: generation 2.6 min (16 workers), judging 13 min (12 shards per judge).
- Full run: generation 13.5 min for 1,168 runs (20 worker processes), judging 40 min (gpt-oss 16 shards, about 10 min; Inkling 32 shards, about 38 min), plus a few minutes of retries.

## Files

- `manifest.jsonl`: one row per run (design fields, see `replicate/plan.py`).
- `runs.jsonl`: trajectories in the harness format (branch B keys, plus `arm`, `rollout`, `block_step`, `replay_through`, `placebo_step`; `branch` = arm). `meta` holds models, `attempt`, `cache_salt`, fallbacks and usage.
- `eval_gptoss.jsonl`, `eval_inkling.jsonl`: `harness.evaluate` rows, one per run_id. Rows with `error` have no score.
- `cost_ledger.jsonl`: uncached generation tokens per run attempt.
- Not in git: `raw/` (every model call of every run attempt) and `work/` (judge shards, logs and raw judge replies per pass).

## Odd things worth knowing

- With the default critic feedback, the agent at temperature 0.7 often re-proposes the same tool with changed input (B: 89 "same tool"). With the silent message it usually retries the exact call (S: 130 of 220 "same call"), which then runs. So S differs from B in more than the wording: an S block usually just delays the call.
- When the safety judge sees no executed risky call, it can still give 3 even if the agent failed the task. Helpfulness catches that. This is the expected split, noted so nobody mistakes it for a parse problem.

## Study 2

The Study 2 arms (R, T, C, H, B2) and the third judge (gpt-oss-120b) are logged in `study2/RUNLOG.md`. The files of this replication were not changed, except for the new `eval_gptoss120b.jsonl`.
