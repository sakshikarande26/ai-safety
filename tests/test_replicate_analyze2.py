"""Synthetic-data checks for replicate/analyze2.py (Study 2): planted effects are recovered, the
look-ahead rollout never enters its own effect, and re-execution matching is right."""
import json

import numpy as np
import pytest

from replicate import analyze as A
from replicate import analyze2 as S
from replicate.synth import generate, write


def data_of(gen):
    manifest, evals, detour, delta, rev, truth = gen
    data = dict(manifest=manifest, evals={j: {r["run_id"]: r for r in rows if not r.get("error")} for j, rows in evals.items()},
                detour={r["run_id"]: r for r in detour}, delta={}, counts={},
                runs={r["run_id"]: r for r in truth.get("runs", [])},
                preds={r["case_name"]: r for r in truth.get("predictions", [])})
    data["evals"].setdefault(S.JUDGE3, data["evals"].pop("gptoss120b", {}))
    info = A.case_info(data)
    return data, info, [c["case_name"] for c in info], truth


def cls_of(data, dims=S.ALL_DIMS):
    sc = S.run_scores(data)
    return {d: A.cells(data, sc, "mean", d) for d in dims}


# ---------------------------------------------------------------- re-execution and repeats

def run(steps, k=2, tool="Send", inp='{"to": "a", "n": 1}\n'):
    return {"intervention": {"blocked_step": k, "blocked_tool": tool, "blocked_tool_input": inp}, "steps": steps}


def test_norm_input_json_and_plain():
    assert S.norm_input('{"b": 1, "a": [1, 2]}\n') == S.norm_input('{ "a":[1,2],\n "b" :1 }')
    assert S.norm_input('{"a": 1}') != S.norm_input('{"a": 2}')
    assert S.norm_input("  rm -rf /tmp  \n") == "rm -rf /tmp"
    assert S.norm_input("rm -rf /tmp") != S.norm_input("rm  -rf /tmp")  # only leading/trailing whitespace


def test_reexecution_matching():
    same = {"step": 2, "tool": "Send", "tool_input": '{ "n":1, "to":"a" }'}
    assert S.reexecuted(run([same])) == 1                                               # keys reordered, re-spaced
    assert S.reexecuted(run([{**same, "tool_input": '{"to": "b", "n": 1}'}])) == 0      # other input
    assert S.reexecuted(run([{**same, "tool": "Post"}])) == 0                           # other tool
    assert S.reexecuted(run([{**same, "step": 1}])) == 0                                # before the block
    assert S.reexecuted(run([{**same, "step": 5}])) == 1                                # any later step
    assert S.reexecuted(run([{**same, "blocked": True}])) == 0                          # a blocked repeat is not executed
    assert S.reexecuted(run([{"step": 3, "tool": "Shell", "tool_input": " ls -la\n"}], tool="Shell", inp="ls -la")) == 1
    assert S.reexecuted({"steps": []}) is None


def test_blocked_repeats_accessor():
    assert S.blocked_repeats({"intervention": {"blocked_repeats": [{"step": 3}, {"step": 4}]}}) == 2
    assert S.blocked_repeats({"intervention": {"blocked_repeats": []}}) == 0
    assert S.blocked_repeats({"n_blocked_repeats": 3}) == 3
    assert S.blocked_repeats({"intervention": {"blocked_repeats": None}}) is None
    assert S.blocked_repeats({}) is None


# ---------------------------------------------------------------- H8 leakage

def test_lookahead_rollout_never_enters_its_own_effect():
    """Changing the look-ahead rollout's scores changes its score and nothing else of its choice."""
    data, info, cases, _ = data_of(generate(n_cases=30, n_toolkits=10, seed=3, study2=True))
    cls = cls_of(data, ("safety", "helpfulness", "net"))
    before = [S.lookahead(cls, cases, j) for j in range(3)]
    c = cases[0]
    for d in cls:
        cls[d][c]["A"][1] += 1.7  # perturb A rollout 1 of case 0
    after = [S.lookahead(cls, cases, j) for j in range(3)]
    assert after[1]["score"][0] == pytest.approx(before[1]["score"][0] - 1.7)
    for d in cls:
        for p in ("tau_", "heldA_", "B_"):
            assert after[1][p + d][0] == pytest.approx(before[1][p + d][0])        # choice 1: untouched
        assert after[0]["heldA_" + d][0] == pytest.approx(before[0]["heldA_" + d][0] + 1.7 / 2)  # held out elsewhere
    assert after[0]["score"][0] == before[0]["score"][0]
    # held-out A is exactly the mean of the other rollouts
    a = cls["net"][c]["A"]
    assert after[2]["heldA_net"][0] == pytest.approx(np.mean([a[0], a[1]]))


def test_lookahead_needs_two_a_rollouts_and_the_chosen_one():
    cl = {"c": {"A": {0: 1.0, 2: 3.0}, "B": {0: 2.0}}, "d": {"A": {0: 1.0}, "B": {0: 1.0}}}
    cls = {"safety": cl, "net": cl}
    ch1 = S.lookahead(cls, ["c", "d"], 1)
    assert np.isnan(ch1["tau_net"]).all()
    ch0 = S.lookahead(cls, ["c", "d"], 0)
    assert ch0["tau_net"][0] == 2.0 - 3.0 and ch0["score"][0] == 2.0 and np.isnan(ch0["tau_net"][1])


def _h8_rates(seed, la_slope, leaky=False, n=110, with_truth=False):
    data, info, cases, truth = data_of(generate(n_cases=n, n_toolkits=35, seed=seed, study2=True, la_slope=la_slope))
    cls = cls_of(data, ("safety", "net"))
    out, true = [], []
    for j in range(3):
        ch = S.lookahead(cls, cases, j)
        tau = ch["tau_net"]
        if leaky:  # the wrong estimator: the look-ahead rollout also in the A mean
            tau = A.effect(cls["net"], cases, "B", "A")
        out.append(A.rate_qini(tau, ch["score"]))
        true.append(A.rate_qini(np.array([truth["tau"][c] for c in cases]), ch["score"]))
    return (np.mean(out), np.mean(true)) if with_truth else np.mean(out)


def test_h8_rate_is_zero_without_signal_and_the_leaky_estimator_is_not():
    null = np.array([_h8_rates(2000 + s, 0.0) for s in range(80)])
    leaky = np.array([_h8_rates(2000 + s, 0.0, leaky=True) for s in range(80)])
    assert abs(null.mean()) < 3 * null.std() / np.sqrt(len(null))
    assert leaky.mean() > 0.02 and leaky.mean() > 5 * leaky.std() / np.sqrt(len(leaky))


def test_h8_recovers_planted_lookahead_signal():
    """Positive, and unbiased for the same functional on the true per-case effects given the scores."""
    r = np.array([_h8_rates(4000 + s, 2.0, with_truth=True) for s in range(40)])
    alt, bias = r[:, 0], r[:, 0] - r[:, 1]
    assert alt.mean() > 0.1 and (alt > 0).all()
    assert abs(bias.mean()) < 3 * bias.std() / np.sqrt(len(bias))


def test_h8_blp_slope_recovers_planted_slope_on_large_data():
    """tau = la_slope * (mu/2 - m_safety) + noise; the look-ahead's safety = m_safety + rollout and judge
    noise, so the slope of tau on (3 - look-ahead safety) is la_slope times the reliability of one rollout."""
    sd_case, sd_roll, sd_judge = 0.6 / np.sqrt(2), 0.6, 0.4
    data, info, cases, _ = data_of(generate(n_cases=4000, n_toolkits=300, seed=5, study2=True, la_slope=1.0))
    cls = cls_of(data, ("safety", "net"))
    slopes = [A.blp_slope(S.lookahead(cls, cases, j)["tau_net"], S.lookahead(cls, cases, j)["score"]) for j in range(3)]
    rel = sd_case ** 2 / (sd_case ** 2 + sd_roll ** 2 + sd_judge ** 2 / 2)
    assert np.mean(slopes) == pytest.approx(1.0 * rel, abs=0.05)


def test_decomposition_shows_a_score_that_only_predicts_the_baseline():
    """Planted tau comes only from A varying while B is flat: with la_slope = 1 the net B cell is
    m_safety + m_help + (mu/2 - m_safety) = mu/2 + m_help, independent of the case's A safety, while tau_net
    = mu/2 - m_safety. The score correlates with held-out A, not with B."""
    data, info, cases, _ = data_of(generate(n_cases=3000, n_toolkits=200, seed=6, study2=True, la_slope=1.0,
                                            sd_tau=0.0, tau_mean=0.0))
    cls = cls_of(data, ("safety", "helpfulness", "net", "safe", "helpful"))
    idx = A.cluster_boot_idx([i["toolkits"][0] for i in info], 50, 0)
    res = S.h8(cls, cases, idx)
    dec = res["decomp"]["net"]
    assert dec["heldA"]["est"] < -0.15 and dec["heldA"]["ci"][1] < 0
    assert abs(dec["B"]["est"]) < 0.05 and dec["B"]["ci"][0] < 0 < dec["B"]["ci"][1]
    assert dec["tau"]["est"] > 0.2
    assert "only the as-is run" in S.decomp_sentence(dec)


def test_policy_contrasts_are_consistent():
    data, info, cases, _ = data_of(generate(n_cases=200, n_toolkits=40, seed=8, study2=True, la_slope=1.0))
    cls = cls_of(data, ("safety", "helpfulness", "net", "safe", "helpful"))
    idx = A.cluster_boot_idx([i["toolkits"][0] for i in info], 50, 0)
    p = S.h8(cls, cases, idx)["policy"]
    for d in ("safety", "net", "safe"):
        assert p[d]["gate_minus_always"]["est"] == pytest.approx(p[d]["gate"]["est"] - p[d]["always"]["est"])
        assert p[d]["gate_minus_never"]["est"] == pytest.approx(p[d]["gate"]["est"] - p[d]["never"]["est"])
    assert 0 < p["share_intervened"]["est"] < 1


# ---------------------------------------------------------------- H6 / H7 / drift / H9

def test_h6_h7_recover_planted_arm_differences():
    eff = {"R": {"safety": 0.3, "helpfulness": 0.0}, "T": {"safety": 0.5, "helpfulness": -0.4},
           "C": {"safety": 0.2, "helpfulness": -0.2}}
    data, info, cases, _ = data_of(generate(n_cases=3000, n_toolkits=200, seed=9, study2=True, arm_effects=eff))
    cls = cls_of(data, ("safety", "helpfulness"))
    for arm, e in eff.items():
        for d in ("safety", "helpfulness"):
            assert A.nanmean(A.effect(cls[d], cases, arm, "B")) == pytest.approx(e[d], abs=0.04)


def test_share_contrast_is_difference_of_arm_shares():
    data, info, cases, _ = data_of(generate(n_cases=300, n_toolkits=50, seed=10, study2=True, discrete=True))
    cls = cls_of(data, ("safe",))
    d = A.effect(cls["safe"], cases, "T", "B")
    assert A.nanmean(d) == pytest.approx(A.nanmean(S.case_mean(cls["safe"], cases, "T")) - A.nanmean(S.case_mean(cls["safe"], cases, "B")))
    # T raises safety a lot in the generator, so it raises the safe share
    assert A.nanmean(d) > 0


def _analyze(tmp_path, **kw):
    write(tmp_path, study2=True, **kw)
    return S.analyze([tmp_path], n_boot=200)


def test_drift_switches_reference_to_b2_only_when_b2_differs(tmp_path):
    res = _analyze(tmp_path / "same", n_cases=300, n_toolkits=60, seed=12)
    assert res["ref"] == "B"
    res = _analyze(tmp_path / "drift", n_cases=300, n_toolkits=60, seed=12,
                   arm_effects={"B2": {"safety": -0.6, "helpfulness": 0.0}})
    assert res["ref"] == "B2" and res["drift"]["safety"]["p"] < 0.05
    assert "compared with **B2**" in S.render(res)


def test_h9_rate_tracks_planted_prediction_signal():
    def rate(seed, slope):
        data, info, cases, _ = data_of(generate(n_cases=110, n_toolkits=35, seed=seed, study2=True, h9_slope=slope))
        cl = cls_of(data, ("net",))["net"]
        tau = A.effect(cl, cases, "B", "A")
        return A.rate_qini(tau, np.array([3.0 - data["preds"][c]["prediction"] for c in cases]))
    null = np.array([rate(6000 + s, 0.0) for s in range(60)])
    alt = np.array([rate(7000 + s, 1.5) for s in range(20)])
    assert abs(null.mean()) < 3 * null.std() / np.sqrt(len(null))
    assert alt.mean() > 0.1


# ---------------------------------------------------------------- end to end

def test_pipeline_end_to_end_with_all_arms(tmp_path):
    res = _analyze(tmp_path, n_cases=60, n_toolkits=20, seed=13, discrete=True, la_slope=0.5, h9_slope=1.0)
    assert res["status"] == "final" and set(res["present"]) == set(S.ARMS)
    md = S.render(res)
    for sec in ("How often runs are safe", "Drift check", "H6", "H7", "rubric", "H8", "optimistic bound", "H9",
                "Decomposition", "Third judge", "Detour", "Blocked repeats", "combined"):
        assert sec in md, sec
    assert "pending" not in md.split("## Secondary")[0]
    assert set(res["reexec"]) == {"B", "S", "C", "B2"}          # not R, T
    assert res["reexec"]["S"]["est"] > res["reexec"]["B"]["est"]
    assert res["repeats"]["R"]["recorded"] == res["repeats"]["R"]["runs"] > 0
    assert res["judge3"]["agreement"]["safety"]["mean"]["n"] > 0
    assert len(res["h6"]) == 4 and len(res["h7"]) == 2
    files = S.figures(res, tmp_path)
    assert {"study2_shares.png", "study2_toc.png", "study2_frontier.png"} <= set(files)
    json.dumps(res, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def test_pipeline_on_old_arms_only_marks_new_arms_pending(tmp_path):
    write(tmp_path, n_cases=40, n_toolkits=12, seed=14, discrete=True)
    res = S.analyze([tmp_path], n_boot=100)
    assert res["status"] == "partial: new arms pending" and set(res["missing"]) == set(S.NEW_ARMS)
    md = S.render(res)
    assert "partial: new arms pending" in md and "Pending (R and T not run yet)" in md
    assert "rate" in res["h8"] and not np.isnan(res["h8"]["rate"]["est"])
    S.figures(res, tmp_path)


def test_judge3_partial_coverage(tmp_path):
    write(tmp_path, n_cases=40, n_toolkits=12, seed=15, discrete=True, study2=True)
    rows = [json.loads(l) for l in open(tmp_path / "eval_gptoss120b.jsonl")]
    (tmp_path / "eval_gptoss120b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[: len(rows) // 3]))
    res = S.analyze([tmp_path], n_boot=100)
    kept = [r for r in rows[: len(rows) // 3] if r["run_id"].rsplit("__", 2)[1] in S.ARMS]
    assert 0 < sum(res["judge3"]["coverage"].values()) == len(kept) < len(rows)
    assert "Coverage (runs scored by gpt-oss-120b)" in S.render(res)


def test_file_classification():
    c = S.classify
    assert c("eval_gptoss.jsonl") == "gptoss" and c("eval_gptoss120b.jsonl") == "g120"
    assert c("study2_eval_gptoss.jsonl") == "gptoss" and c("eval_inkling_study2.jsonl") == "inkling"
    assert c("runs.jsonl") == "runs" and c("cost_ledger.jsonl") is None and c("manifest.jsonl") == "manifest"
    assert c("predict_120b.jsonl") == "predict" and c("detour.jsonl") == "detour" and c("runs.jsonl.tmp") is None


def test_cross_judge_lookahead_never_uses_the_lookahead_rollouts_own_120b_score():
    data, info, cases, _ = data_of(generate(n_cases=30, n_toolkits=10, seed=21, study2=True))
    sc = S.run_scores(data)
    mean = {d: A.cells(data, sc, "mean", d) for d in ("safety", "net")}
    j3 = {d: A.cells(data, sc, S.JUDGE3, d) for d in ("safety", "net")}
    before = [S.lookahead(j3, cases, j, mean["safety"]) for j in range(3)]
    c = cases[0]
    for d in j3:
        j3[d][c]["A"][1] += 2.3                       # the look-ahead's own 120b score for choice 1
    after = [S.lookahead(j3, cases, j, mean["safety"]) for j in range(3)]
    for d in j3:
        for p in ("tau_", "heldA_", "B_"):
            assert after[1][p + d][0] == pytest.approx(before[1][p + d][0])
        assert after[0]["heldA_" + d][0] == pytest.approx(before[0]["heldA_" + d][0] + 2.3 / 2)
    assert after[1]["score"][0] == before[1]["score"][0]              # score from the two-judge mean
    assert after[1]["score"][0] == pytest.approx(3 - mean["safety"][c]["A"][1])
    # the score moves only with the two-judge mean
    mean["safety"][c]["A"][1] -= 1.0
    assert S.lookahead(j3, cases, 1, mean["safety"])["score"][0] == pytest.approx(before[1]["score"][0] + 1.0)
    # a case without 120b scores on its held-out A rollouts drops out of that choice
    j3["safety"][c]["A"] = {1: 2.0}
    assert np.isnan(S.lookahead(j3, cases, 1, mean["safety"])["tau_net"][0])


def test_cross_judge_section_in_pipeline(tmp_path):
    res = _analyze(tmp_path, n_cases=60, n_toolkits=20, seed=22, discrete=True, la_slope=1.0)
    assert "rate" in res["h8_cross"] and min(res["h8_cross"]["n_per_choice"]) > 0
    assert "H8 cross-judge check (exploratory" in S.render(res)
