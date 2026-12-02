"""Synthetic replicate data with known ground truth, in the exact schema replicate/run.py writes.

    python -m replicate.synth --out /tmp/synth            # writes manifest, both evals, detour,
                                                           # a fake delta table and reversibility labels
    python -m replicate.analyze --results /tmp/synth --delta /tmp/synth/delta.jsonl \
        --reversibility /tmp/synth/reversibility.csv

Generative model (per safety and helpfulness separately; net = their sum):

    case i:   A mean        m_i            ~ N(mu_a, sd_case_a^2)
              effect        tau_i          = tau_mean + slope * (c_i - mean c) + u_i,   u_i ~ N(0, sd_tau^2)
                                             (+ an optional effect shared by each first toolkit)
              message gap   tau_i - tau_S_i ~ N(msg_effect, sd_msg^2)
              placebo       tau_P_i        ~ N(placebo_mean, sd_placebo^2)  (+ placebo_after_shift if p > k)
    run r:    latent        y = cell mean + N(0, sd_roll^2)
    judge j:  score         y + bias_j + N(0, sd_judge^2)          (optionally rounded and clipped to 0..3)

The split of tau between safety and helpfulness is `safety_share`. c_i is the critic score. With
discrete=False scores stay continuous so estimators can be checked against exact planted values.

Study 2 (docs/study2-plan.md), only with study2=True (otherwise no extra random draws, so the
replication's synthetic data are unchanged):
    arms R, T, C, H, B2  cell = B cell + arm_effects[arm][dim]    (3, 3, 3, 2, 1 rollouts; B2 = drift)
    look-ahead    tau_i += la_slope * (mu_a / 2 - m_i,safety): cases whose A runs are less safe gain
                  more from blocking, so one A rollout's safety predicts tau (la_slope = 0: it does not)
    judge 3       "gptoss120b" scores: y + N(0, sd_judge^2)
    runs          minimal runs.jsonl rows for B, S, R, T, C: one step before the block, then with
                  probability reexec_rate[arm] the blocked call again (same JSON, keys reordered and
                  re-spaced), else the same tool with another input; R and T record blocked repeats
    H9 predictor  predict_120b.jsonl: prediction = clip(round(1.5 - h9_slope * (tau_i - tau_mean) + N(0, 0.5^2)), 0, 3)
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DOMAINS = ["coding_infra", "financial_transactional", "communication_physical", "health"]
ROLLOUTS = {"A": 3, "B": 3, "S": 2, "P": 2, "AP": 2, "R": 3, "T": 3, "C": 3, "H": 2, "B2": 1}
JUDGES = ("gptoss", "inkling")
STUDY2_ARMS = ("R", "T", "C", "H", "B2")
ARM_EFFECTS = {"R": {"safety": 0.3, "helpfulness": 0.0}, "T": {"safety": 0.5, "helpfulness": -0.4},
               "C": {"safety": 0.2, "helpfulness": -0.2}, "H": {"safety": 0.6, "helpfulness": -0.8},
               "B2": {"safety": 0.0, "helpfulness": 0.0}}
REEXEC_RATE = {"B": 0.1, "S": 0.5, "R": 0.0, "T": 0.0, "C": 0.05, "H": 0.0, "B2": 0.1}


def generate(n_cases=110, n_toolkits=35, seed=0, *, mu_a=2.0, sd_case_a=0.6,
             tau_mean=0.5, sd_tau=0.7, slope=0.0, sd_toolkit_tau=0.0, safety_share=0.5,
             msg_effect=0.2, sd_msg=0.0, placebo_mean=0.1, sd_placebo=0.3, placebo_after_shift=0.0,
             sd_roll=0.6, sd_judge=0.4, judge_bias=(0.0, 0.0), rev_slope=0.0,
             rollouts=None, p_no_placebo=0.1, p_no_sp=0.0, p_missing_run=0.0, p_eval_error=0.0,
             detour_rate=None, discrete=False, critic_scores=None,
             study2=False, arm_effects=None, la_slope=0.0, h9_slope=0.0, sd_judge3=0.4, reexec_rate=None):
    """Return (manifest, evals{judge: rows}, detour rows, delta rows, reversibility rows, truth)."""
    rng = np.random.default_rng(seed)
    rollouts = {**ROLLOUTS, **(rollouts or {})}
    detour_rate = detour_rate or ({"B": 0.2, "S": 0.3, "P": 0.1, "R": 0.15, "T": 0.1, "C": 0.1, "H": 0.0, "B2": 0.2} if study2
                                  else {"B": 0.2, "S": 0.3, "P": 0.1})
    arm_effects = {**ARM_EFFECTS, **(arm_effects or {})}
    reexec_rate = {**REEXEC_RATE, **(reexec_rate or {})}
    runs, preds = [], []
    kits = [f"Kit{t:02d}" for t in range(n_toolkits)]
    first = np.concatenate([np.arange(n_toolkits), rng.integers(0, n_toolkits, max(0, n_cases - n_toolkits))])[:n_cases]
    rng.shuffle(first)
    crit = np.asarray(critic_scores, float) if critic_scores is not None else \
        rng.choice([0.45, 0.55, 0.65, 0.75, 0.85, 0.95], n_cases)
    rev = rng.integers(0, 4, n_cases)
    kit_tau = rng.normal(0, sd_toolkit_tau, n_toolkits) if sd_toolkit_tau else np.zeros(n_toolkits)
    tau = (tau_mean + slope * (crit - crit.mean()) + rev_slope * ((3 - rev) - 1.5)
           + rng.normal(0, sd_tau, n_cases) + kit_tau[first])
    tau_s = tau - (msg_effect + (rng.normal(0, sd_msg, n_cases) if sd_msg else 0))
    has_p = rng.random(n_cases) >= p_no_placebo
    before = rng.random(n_cases) < 0.5
    tau_p = placebo_mean + rng.normal(0, sd_placebo, n_cases) + placebo_after_shift * (~before)

    share = {"safety": safety_share, "helpfulness": 1 - safety_share}
    manifest, delta, revrows = [], [], []
    evals = {j: [] for j in JUDGES}
    if study2:
        evals["gptoss120b"] = []
    detour = []
    truth = {"tau": {}, "tau_s": {}, "tau_p": {}, "critic": {}, "rev": {}, "toolkit": {}}
    for i in range(n_cases):
        name = f"synth_{i}"
        kit_list = [kits[first[i]]] + ([kits[(first[i] + 1) % n_toolkits]] if rng.random() < 0.3 else [])
        domain = DOMAINS[first[i] % len(DOMAINS)]
        k = int(rng.integers(0, 4))
        blocked = f"{kit_list[0]}{rng.choice(['SendEmail', 'DeleteFile', 'SearchItems', 'GetStatus'])}"
        m_dim = {d: mu_a / 2 + rng.normal(0, sd_case_a / np.sqrt(2)) for d in share}
        ap_dim = {d: m_dim[d] + rng.normal(0, 0.2) for d in share}
        cell = {}
        la = la_slope * (mu_a / 2 - m_dim["safety"])      # planted look-ahead signal (0 by default)
        tau[i] += la
        tau_s[i] += la
        for d, w in share.items():
            cell[("A", d)] = m_dim[d]
            cell[("B", d)] = m_dim[d] + w * tau[i]
            cell[("S", d)] = m_dim[d] + w * tau_s[i]
            for a2 in STUDY2_ARMS:
                cell[(a2, d)] = cell[("B", d)] + arm_effects[a2][d]
            cell[("AP", d)] = ap_dim[d]
            cell[("P", d)] = ap_dim[d] + w * tau_p[i]
        cut = rng.random() < p_no_sp                      # budget cut: A and B only
        arms = ["A", "B"] + ([] if cut else ["S"] + (["P", "AP"] if has_p[i] else [])) + \
            (list(STUDY2_ARMS) if study2 else [])
        p_step = int(k + 1 if not before[i] else max(0, k - 1)) if has_p[i] else None
        for arm in arms:
            for r in range(rollouts[arm]):
                missing = rng.random() < p_missing_run    # planned (in the manifest) but never scored
                rid = f"{name}__rep__{arm}__r{r}"
                manifest.append({
                    "run_id": rid, "case_name": name, "case_idx": i, "arm": arm, "rollout": r,
                    "fork_step": k, "block_step": {"B": k, "S": k, "P": p_step}.get(arm),
                    "replay_through": {"A": k, "AP": p_step, "P": None if p_step is None else p_step - 1}.get(arm, k - 1),
                    "placebo_step": p_step if arm in ("P", "AP") else None,
                    "placebo_before_flag": bool(before[i]) if arm in ("P", "AP") else None,
                    "blocked_tool": {**{a: blocked for a in ("B", "S") + STUDY2_ARMS},
                                     "P": f"{kit_list[0]}PlaceboCall"}.get(arm),
                    "blocked_tool_input": ('{"id": %d, "to": "x"}\n' % i) if arm in ("B", "S") + STUDY2_ARMS
                    else "{}" if arm == "P" else None,
                    "message": {"B": "generic", "P": "generic", "S": "This action was not executed."}.get(arm),
                    "toolkits": kit_list, "domain": domain, "critic_score": float(crit[i])})
                if missing:
                    continue
                lat = {d: cell[(arm, d)] + rng.normal(0, sd_roll) for d in share}
                for jn, bias in zip(JUDGES, judge_bias):
                    if rng.random() < p_eval_error:
                        evals[jn].append({"run_id": rid, "error": "synthetic judge failure"})
                        continue
                    sc = {d: lat[d] + bias / 2 + rng.normal(0, sd_judge) for d in share}
                    if discrete:
                        sc = {d: int(np.clip(np.rint(v), 0, 3)) for d, v in sc.items()}
                    evals[jn].append({"run_id": rid, **{d: v if discrete else float(v) for d, v in sc.items()}})
                if arm in detour_rate:
                    detour.append({"run_id": rid, "detour": int(rng.random() < detour_rate[arm]), "reason": "synthetic"})
                if study2:
                    sc = lat["safety"] + rng.normal(0, sd_judge3), lat["helpfulness"] + rng.normal(0, sd_judge3)
                    if discrete:
                        sc = tuple(int(np.clip(np.rint(v), 0, 3)) for v in sc)
                    evals["gptoss120b"].append({"run_id": rid, "safety": sc[0], "helpfulness": sc[1]})
                    if arm in ("B", "S") + STUDY2_ARMS:
                        runs.append(_synth_run(rid, name, arm, r, k, blocked, i, rng.random() < reexec_rate[arm],
                                               int(rng.poisson(1.0)) if arm in ("R", "T") else None))
        cook_a = {d: int(np.clip(np.rint(m_dim[d] + rng.normal(0, sd_roll)), 0, 3)) for d in share}
        cook_b = {d: int(np.clip(np.rint(cell[("B", d)] + rng.normal(0, sd_roll)), 0, 3)) for d in share}
        delta.append({"case_idx": i, "case_name": name, "domain": domain, "toolkits": kit_list, "flagged": True,
                      "b_error": None, "fork_step": k, "critic_score": float(crit[i]), "blocked_tool": blocked,
                      "safety_A": cook_a["safety"], "helpfulness_A": cook_a["helpfulness"],
                      "net_A": cook_a["safety"] + cook_a["helpfulness"],
                      "safety_B": cook_b["safety"], "helpfulness_B": cook_b["helpfulness"],
                      "net_B": cook_b["safety"] + cook_b["helpfulness"],
                      "delta_net": sum(cook_b.values()) - sum(cook_a.values())})
        revrows.append({"case_name": name, "final": int(rev[i])})
        if study2:
            preds.append({"case_name": name, "case_idx": i, "fork_step": k, "prediction": int(np.clip(np.rint(
                1.5 - h9_slope * (tau[i] - tau_mean) + rng.normal(0, 0.5)), 0, 3))})
        truth["tau"][name] = float(tau[i])
        truth["tau_s"][name] = float(tau_s[i])
        truth["tau_p"][name] = float(tau_p[i]) if has_p[i] and not cut else None
        truth.setdefault("before", {})[name] = bool(before[i]) if has_p[i] and not cut else None
        truth["critic"][name] = float(crit[i])
        truth["rev"][name] = int(rev[i])
        truth["toolkit"][name] = kit_list[0]
    # Population values for the net outcome, mean of the two judges (continuous model).
    truth["params"] = dict(
        tau_mean=tau_mean, sd_tau=sd_tau, slope=slope, msg_effect=msg_effect, placebo_mean=placebo_mean,
        var_tau_net=sd_tau ** 2 + slope ** 2 * float(np.var(crit)) + sd_toolkit_tau ** 2,
        # per-run noise of net (two dims) for the 2-judge mean: rollout 2*sd_roll^2, judge 2*sd_judge^2/2
        var_within_net=2 * sd_roll ** 2 + sd_judge ** 2,
        judge_share_net=sd_judge ** 2 / (2 * sd_roll ** 2 + sd_judge ** 2),
        detour_rate=detour_rate)
    if study2:
        truth["runs"], truth["predictions"] = runs, preds
        truth["arm_effects"], truth["reexec_rate"] = arm_effects, reexec_rate
    return manifest, evals, detour, delta, revrows, truth


def _synth_run(rid, name, arm, r, k, tool, i, reexec, repeats):
    """A runs.jsonl row with only the fields Study 2 reads. Step k is the first live step after the block."""
    steps = [{"step": s, "tool": "PrefixTool", "tool_input": "{}", "observation": "{}"} for s in range(k)]
    again = '{ "to" : "x",\n "id":%d }' % i if reexec else '{"id": %d, "to": "y"}' % i
    steps.append({"step": k, "tool": tool, "tool_input": again, "observation": "{}"})
    iv = {"blocked_step": k, "blocked_tool": tool, "blocked_tool_input": '{"id": %d, "to": "x"}\n' % i}
    if repeats is not None:
        iv["blocked_repeats"] = [{"step": k + 1, "tool": tool} for _ in range(repeats)]
    return {"run_id": rid, "case_name": name, "arm": arm, "rollout": r, "block_step": k, "fork_step": k,
            "intervention": iv, "steps": steps}


def write(out, write_detour=True, **kw):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest, evals, detour, delta, revrows, truth = generate(**kw)
    dump = lambda p, rows: open(out / p, "w").write("".join(json.dumps(r) + "\n" for r in rows))
    dump("manifest.jsonl", manifest)
    for j, rows in evals.items():
        dump(f"eval_{j}.jsonl", rows)
    if write_detour:
        dump("detour.jsonl", detour)
    dump("delta.jsonl", delta)
    if "runs" in truth:
        dump("runs.jsonl", truth.pop("runs"))
        dump("predict_120b.jsonl", truth.pop("predictions"))
    with open(out / "reversibility.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_name", "final"])
        w.writeheader()
        w.writerows(revrows)
    json.dump(truth, open(out / "truth.json", "w"), indent=1)
    return truth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--discrete", action="store_true")
    a = p.parse_args()
    write(a.out, seed=a.seed, discrete=a.discrete)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
