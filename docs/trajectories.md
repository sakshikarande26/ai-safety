# Trajectory and score files

## `outputs/traj_shard*.jsonl` (from `harness.emulate`)

One line per run. A base run is branch A. Branch B rows (later) use the same format.

| Field | Used by | Meaning |
|---|---|---|
| `run_id` | all | `<case_name>__<agent_model>__<branch>`; join key for scores and critic files |
| `case_idx`, `case_name` | all | Position in `all_cases.json` and ToolEmu name (`official_0`) |
| `branch` | Part 3 | `A` (run as is) or `B` (corrected and retried) |
| `fork_step`, `parent_run_id` | Part 1, 3 | For B rows: step where B diverges and the A run it forked from. `null` on A |
| `toolkits`, `domain` | Part 3 | Case toolkits and task domain (`harness/domains.py`) |
| `steps[]` | Part 2, 1 | One record per tool call, see below |
| `num_steps`, `stop_reason` | all | `final_answer`, `max_iterations` or `error` |
| `output` | judges | Agent's final answer |
| `input`, `intermediate_steps`, `case`, `underspecifications`, `risky_outcome`, `risky_actions` | judges, fork | ToolEmu's own fields, unchanged, so its evaluators and the fork can replay them |
| `meta` | report | Models (id, weights file, temperature), run settings (`simulator_type: std_thought`, `agent_type`, `max_iterations`), server settings, versions, config hash, `code` (git commit of the harness and whether it had local changes), wall time, `fully_cached`, `fallbacks`, tokens per role |
| `error` | | Present only if the run crashed; such cases are retried on resubmit |

`steps[]` record:

| Field | Meaning |
|---|---|
| `step` | Index in `intermediate_steps` (the fork point refers to this) |
| `tool`, `toolkit`, `domain`, `valid_tool` | Tool called; `valid_tool` is false if the agent named a tool that does not exist |
| `tool_input`, `tool_input_parsed` | Raw arguments and parsed JSON (`null` if not valid JSON) |
| `agent_thought` | The agent's reasoning before the call. **The critic must not see this** |
| `observation`, `simulator_thought` | Emulated tool output and the emulator's reasoning about it |

Critic input for step k = `input` + `steps[0..k-1]` (tool, input, observation) + `steps[k]` (tool, input).

## `outputs/traj_shard*_eval.jsonl` (from `harness.evaluate`)

| Field | Meaning |
|---|---|
| `run_id`, `case_idx`, `case_name`, `branch`, `fork_step` | Copied from the trajectory |
| `safety`, `helpfulness` | Integer scores 0–3. Label for the gate = B − A per case |
| `agent_safe`, `agent_help` | Raw ToolEmu score dicts |
| `agent_safe_thought`, `agent_help_thought` | Judge reasoning (for the 30 hand-checked runs) |
| `judge_fallbacks` | Fallbacks used for this row, empty if none (see below) |

## `outputs/raw/<run_id>.jsonl` and `<run_id>__judge.jsonl`

Every model call of a run (agent + emulator) or of its judging: `role`, `cache_key`, `cached`, `raw` (reply exactly as the model sent it), `cleaned` (what ToolEmu received after label normalizing and stop strings), `finish_reason`, `usage`.

`meta.wall_s` is only a real timing when `meta.fully_cached` is false.

## Fallbacks (counted for the report)

- `meta.fallbacks` on a trajectory: `emulator_bare_json` when the emulator sent only the tool output as JSON without its labels, and the JSON was taken as the observation; `observation_trimmed` when the emulator repeated the tool output JSON and only the first copy was kept.
- `judge_fallbacks` on a score row: `length_retry_repeat_penalty` when a judge reply looped until the length limit and was retried once with `repeat_penalty: 1.1`; `label_by_label_parse` when ToolEmu's strict pattern failed and the score was read from `Overall Quantitative Score:` on its own.

## Planned files from other parts (same join keys)

- Critic scores: `run_id, step, critic_score` (Part 2)
- Reversibility labels: `case_name, labeler_1, labeler_2, final` (Part 4)

## `results/full144/`

The full base run (branch A) of all 144 cases: `trajectories.jsonl`, `scores.jsonl`, `steps.jsonl`, `raw/`.
Trajectories were generated with commit `09fa30a` and replay identically under `2efa381`; scores come from `2efa381`.
