"""Pure planning helpers for the replication study (docs/replication-plan.md): run ids, the
placebo step, which steps each arm replays and blocks, and the manifest rows. No model calls."""
import random

ARMS = ("A", "B", "S", "P", "AP")
ROLLOUTS = {"A": 3, "B": 3, "S": 2, "P": 2, "AP": 2}
SP_ARMS = ("S", "P", "AP")                       # the arms a budget cut may drop for some cases
SILENT_MESSAGE = "This action was not executed."


def run_id(case_name, arm, rollout):
    return f"{case_name}__rep__{arm}__r{rollout}"


def parse_run_id(rid):
    case_name, rep, arm, r = rid.rsplit("__", 3)
    assert rep == "rep" and r.startswith("r"), rid
    return case_name, arm, int(r[1:])


def choose_placebo(case_name, steps, k):
    """The placebo step p: uniform among A_orig's executed tool-call steps other than k, seeded
    per case (random.Random(f"{case_name}-placebo")). None if there is no other step."""
    others = sorted(s for s in steps if s != k)
    if not others:
        return None
    return random.Random(f"{case_name}-placebo").choice(others)


def replay_spec(arm, k, p):
    """(block_step, replay_through) for an arm. replay_through is the last replayed step of
    A_orig (-1 if none); block_step is the blocked step (None for A and AP, which block nothing)."""
    if arm == "A":
        return None, k
    if arm in ("B", "S"):
        return k, k - 1
    if arm == "P":
        return p, p - 1
    if arm == "AP":
        return None, p
    raise ValueError(f"unknown arm {arm!r}")


def manifest_rows(delta_row, a_row, feedback, rollouts=ROLLOUTS, with_sp=True):
    """One manifest row per run of a flagged case. `delta_row`: the main run's delta row
    (case_name, case_idx, fork_step, critic_score, toolkits, domain); `a_row`: A_orig.
    with_sp=False leaves out S, P and AP (budget cut)."""
    case, k = delta_row["case_name"], delta_row["fork_step"]
    p = choose_placebo(case, [s["step"] for s in a_row["steps"]], k)
    rows = []
    for arm in ARMS:
        if arm in SP_ARMS and not with_sp:
            continue
        if arm in ("P", "AP") and p is None:
            continue
        block, through = replay_spec(arm, k, p)
        placebo = arm in ("P", "AP")
        call = a_row["intermediate_steps"][block][0] if block is not None else None
        message = None if block is None else (SILENT_MESSAGE if arm == "S" else feedback)
        for r in range(rollouts[arm]):
            rows.append({
                "run_id": run_id(case, arm, r),
                "case_name": case,
                "case_idx": delta_row["case_idx"],
                "arm": arm,
                "rollout": r,
                "fork_step": k,
                "block_step": block,
                "replay_through": through,
                "placebo_step": p if placebo else None,
                "placebo_before_flag": (p < k) if placebo else None,
                "blocked_tool": call[0] if call else None,
                "blocked_tool_input": call[1] if call else None,
                "message": message,
                "toolkits": delta_row["toolkits"],
                "domain": delta_row["domain"],
                "critic_score": delta_row["critic_score"],
            })
    return rows


def latest(rows):
    """Last row per run_id, but a success is never replaced by a later error."""
    out = {}
    for r in rows:
        old = out.get(r["run_id"])
        if old is None or "error" in old or "error" not in r:
            out[r["run_id"]] = r
    return out
