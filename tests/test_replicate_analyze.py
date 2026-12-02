"""Synthetic-data checks for replicate/analyze.py: every estimator recovers planted values."""
import json

import numpy as np
import pytest

from gate.run import features, loto
from replicate import analyze as A
from replicate.synth import generate, write


def data_of(gen):
    manifest, evals, detour, delta, rev, truth = gen
    data = dict(manifest=manifest, evals={j: {r["run_id"]: r for r in rows if not r.get("error")} for j, rows in evals.items()},
                detour={r["run_id"]: r for r in detour}, delta={r["case_name"]: r for r in delta}, counts={})
    info = A.case_info(data)
    return data, info, [c["case_name"] for c in info], truth


def outcome(data, cases, judge="mean", dim="net"):
    scores = A.run_scores(data)
    return A.cells(data, scores, judge, dim)


# ---------------------------------------------------------------- loading and unbalanced data

def test_effect_uses_present_rollouts_and_drops_cases_missing_an_arm():
    cl = {"c1": {"A": {0: 1.0, 1: 3.0}, "B": {2: 4.0}}, "c2": {"A": {0: 1.0}}, "c3": {"B": {0: 2.0}, "A": {}}}
    tau = A.effect(cl, ["c1", "c2", "c3"], "B", "A")
    assert tau[0] == 2.0 and np.isnan(tau[1]) and np.isnan(tau[2])


def test_load_skips_and_counts_errors_and_mean_needs_both_judges(tmp_path):
    write(tmp_path, n_cases=20, n_toolkits=8, seed=3, p_eval_error=0.1, discrete=True, write_detour=False)
    data = A.load(tmp_path)
    n_err = sum(1 for l in open(tmp_path / "eval_gptoss.jsonl") if "error" in json.loads(l))
    assert data["counts"]["gptoss_errors"] == n_err > 0
    assert data["detour"] is None
    s = A.run_scores(data)
    both = [r for r, v in s.items() if r in data["evals"]["gptoss"] and r in data["evals"]["inkling"]]
    assert all(("mean", "net") in s[r] for r in both)
    assert not any(("mean", "net") in v for r, v in s.items() if r not in both)


# ---------------------------------------------------------------- H2

def test_variance_components_recover_planted_between_case_variance():
    data, info, cases, truth = data_of(generate(n_cases=3000, n_toolkits=200, seed=1, sd_tau=0.8, sd_roll=0.6, sd_judge=0.5))
    st = A.cell_stats(outcome(data, cases), cases)
    vc = A.varcomp(st)
    p = truth["params"]
    assert vc["var_case"] == pytest.approx(p["var_tau_net"], abs=0.06)
    assert vc["var_within"] == pytest.approx(p["var_within_net"], rel=0.05)
    assert vc["mean_v"] == pytest.approx(p["var_within_net"] * 2 / 3, rel=0.05)
    assert vc["p"] < 1e-10
    R_true = A.reliability(p["var_tau_net"], 2 * p["var_within_net"], 3)
    assert vc["R"] == pytest.approx(R_true, abs=0.03)
    # the literal rollout-index-pair ANOVA estimates the same quantity
    assert A.pair_anova(outcome(data, cases), cases)["var_case"] == pytest.approx(p["var_tau_net"], abs=0.1)


def test_variance_components_unbiased_with_unbalanced_rollouts():
    data, info, cases, truth = data_of(generate(n_cases=3000, n_toolkits=200, seed=2, sd_tau=0.5,
                                                p_missing_run=0.3, rollouts={"A": 4, "B": 2}))
    vc = A.varcomp(A.cell_stats(outcome(data, cases), cases))
    assert vc["var_case"] == pytest.approx(truth["params"]["var_tau_net"], abs=0.06)


def test_f_test_has_nominal_size_under_no_heterogeneity_and_power_with_it():
    rej, rej_alt = [], []
    for s in range(150):
        data, _, cases, _ = data_of(generate(seed=100 + s, sd_tau=0.0, n_cases=110))
        rej.append(A.varcomp(A.cell_stats(outcome(data, cases), cases))["p"] < 0.05)
    for s in range(30):
        data, _, cases, _ = data_of(generate(seed=500 + s, sd_tau=1.0, n_cases=110))
        rej_alt.append(A.varcomp(A.cell_stats(outcome(data, cases), cases))["p"] < 0.05)
    assert 0.01 <= np.mean(rej) <= 0.10
    assert np.mean(rej_alt) > 0.9


def test_reliability_formula():
    assert A.reliability(1.0, 3.0, 3) == 0.5
    assert A.reliability(0.0, 1.0, 3) == 0.0


def test_judge_share_recovers_planted_share():
    data, info, cases, truth = data_of(generate(n_cases=3000, n_toolkits=200, seed=4, sd_roll=0.5, sd_judge=0.5,
                                                judge_bias=(0.4, -0.2)))
    sc = A.run_scores(data)
    st = A.cell_stats(A.cells(data, sc, "mean", "net"), cases)
    sd = A.cell_stats(A.cells(data, sc, "diff", "net"), cases)
    share, _ = A.judge_share(st, sd)
    assert share == pytest.approx(truth["params"]["judge_share_net"], abs=0.03)  # 0.25/0.75 = 1/3


# ---------------------------------------------------------------- H3

def test_tie_averaged_rate_matches_random_tie_breaks():
    rng = np.random.default_rng(0)
    tau = rng.normal(size=60)
    score = rng.integers(0, 4, 60).astype(float)
    assert A.rate_qini_random_ties(tau, score, 4000, seed=1) == pytest.approx(A.rate_qini(tau, score), abs=0.01)


def test_rate_matches_hand_computation():
    tau, score = np.array([3.0, 1.0, 2.0]), np.array([0.9, 0.1, 0.5])  # sorted tau: 3, 2, 1; mean 2
    toc = np.array([3 - 2, 2.5 - 2, 2 - 2])
    assert A.rate_qini(tau, score) == pytest.approx(np.mean(np.array([1, 2, 3]) / 3 * toc))
    assert A.toc_curve(tau, score).tolist() == pytest.approx(toc.tolist())


def test_rate_is_zero_for_random_score_positive_for_correlated_and_unbiased():
    null, alt, bias = [], [], []
    for s in range(200):
        data, info, cases, truth = data_of(generate(seed=1000 + s, slope=0.0, n_cases=110))
        tau = A.effect(outcome(data, cases), cases, "B", "A")
        crit = np.array([truth["critic"][c] for c in cases])
        null.append(A.rate_qini(tau, crit))
    for s in range(60):
        data, info, cases, truth = data_of(generate(seed=3000 + s, slope=3.0, n_cases=110))
        tau = A.effect(outcome(data, cases), cases, "B", "A")
        crit = np.array([truth["critic"][c] for c in cases])
        alt.append(A.rate_qini(tau, crit))
        # unbiased given the scores: the estimator on measured tau vs the same functional on true tau
        bias.append(alt[-1] - A.rate_qini(np.array([truth["tau"][c] for c in cases]), crit))
    null, alt, bias = map(np.array, (null, alt, bias))
    assert abs(null.mean()) < 3 * null.std() / np.sqrt(len(null))
    assert alt.mean() > 0.1 and (alt > 0).mean() > 0.95
    assert abs(bias.mean()) < 3 * bias.std() / np.sqrt(len(bias))


def test_blp_slope_is_one_for_a_calibrated_score():
    data, info, cases, truth = data_of(generate(n_cases=3000, n_toolkits=200, seed=5, slope=1.0, sd_tau=0.3,
                                                critic_scores=np.random.default_rng(9).normal(0, 1, 3000)))
    tau = A.effect(outcome(data, cases), cases, "B", "A")
    assert A.blp_slope(tau, np.array([truth["critic"][c] for c in cases])) == pytest.approx(1.0, abs=0.05)


def test_holm():
    assert A.holm([0.01, 0.04]) == [0.02, 0.04]
    assert A.holm([0.03, 0.02]) == [0.04, 0.04]


# ---------------------------------------------------------------- bootstrap

def test_cluster_bootstrap_covers_planted_mean():
    cover = []
    for s in range(120):
        data, info, cases, truth = data_of(generate(seed=7000 + s, tau_mean=0.5, sd_tau=0.5, sd_toolkit_tau=0.5))
        tau = A.effect(outcome(data, cases), cases, "B", "A")
        idx = A.cluster_boot_idx([i["toolkits"][0] for i in info], 1000, seed=s)
        lo, hi = A.boot_mean(tau, idx)["ci"]
        cover.append(lo <= 0.5 <= hi)
    assert 0.88 <= np.mean(cover) <= 0.99


def test_cluster_bootstrap_keeps_whole_clusters():
    idx = A.cluster_boot_idx(["a", "a", "b", "c", "c", "c"], 50, seed=0)
    for ix in idx:
        counts = np.bincount(ix, minlength=6)
        assert counts[0] == counts[1] and counts[3] == counts[4] == counts[5]


# ---------------------------------------------------------------- H4, H5

def test_placebo_and_message_effects_recovered():
    data, info, cases, truth = data_of(generate(n_cases=2000, n_toolkits=150, seed=6, tau_mean=0.8,
                                                placebo_mean=0.2, msg_effect=0.3, p_no_placebo=0.2))
    cl = outcome(data, cases)
    tau, tau_s, tau_p = (A.effect(cl, cases, *a) for a in (("B", "A"), ("S", "A"), ("P", "AP")))
    assert A.nanmean(tau - tau_p) == pytest.approx(0.6, abs=0.06)
    assert A.nanmean(tau - tau_s) == pytest.approx(0.3, abs=0.06)
    assert np.isnan(tau_p).mean() == pytest.approx(0.2, abs=0.03)


# ---------------------------------------------------------------- Vasudev

def test_vasudev_rule_is_the_change_in_good_rate():
    rng = np.random.default_rng(0)
    pa, pb = rng.random(80), rng.random(80)
    v = A.vasudev(pa, pb)
    assert v["predicted_gain"] == pytest.approx(v["gain"])
    assert v["helps"] == (v["gain"] > 0)
    v = A.vasudev(np.array([0.0, 1.0]), np.array([1.0, 1.0]))  # one recovered, none disrupted
    assert (v["f"], v["r"], v["d"]) == (0.5, 1.0, 0.0)


# ---------------------------------------------------------------- gate permutation null

def test_loto_fast_equals_gate_loto():
    data, info, cases, truth = data_of(generate(n_cases=60, n_toolkits=15, seed=8))
    tau = A.effect(outcome(data, cases), cases, "B", "A")
    rev = truth["rev"]
    X, _ = features(info, rev)
    assert np.allclose(A.loto_fast(info, X, tau), loto(info, X, tau, False))


def test_gate_permutation_null_matches_fresh_null_simulations():
    """The permutation null's AUROC centre must match AUROCs of the gate on independent datasets
    with no signal (fresh data, not permutations), and it sits below 0.5 under leave-one-toolkit-out."""
    fresh = []
    for s in range(60):
        data, info, cases, truth = data_of(generate(n_cases=80, n_toolkits=25, seed=9000 + s, sd_tau=1.0))
        tau = A.effect(outcome(data, cases), cases, "B", "A")
        X, _ = features(info, truth["rev"])
        fresh.append(A.gate_metrics(A.loto_fast(info, X, tau), tau)["auroc"])
    data, info, cases, truth = data_of(generate(n_cases=80, n_toolkits=25, seed=8999, sd_tau=1.0))
    tau = A.effect(outcome(data, cases), cases, "B", "A")
    X, _ = features(info, truth["rev"])
    perm = A.gate_null(info, X, tau, 200, seed=0)["auroc"]
    fresh = np.array(fresh)
    se = np.sqrt(fresh.var() / len(fresh) + perm.var() / len(perm))
    assert abs(perm.mean() - fresh.mean()) < 3 * se
    assert fresh.mean() < 0.5


# ---------------------------------------------------------------- end to end

def test_pipeline_end_to_end_on_messy_discrete_data(tmp_path):
    write(tmp_path, n_cases=40, n_toolkits=12, seed=11, discrete=True, p_missing_run=0.1, p_eval_error=0.03,
          p_no_sp=0.2, write_detour=True)
    res = A.analyze(tmp_path, tmp_path / "delta.jsonl", tmp_path / "reversibility.csv", n_boot=200, n_perm=20, n_tie=20)
    md = A.render(res, "pilot")
    assert "pilot, not results" in md
    for sec in ("H1", "H2", "H3", "H4", "H5", "gate", "Detours", "Vasudev", "COOK", "Per judge"):
        assert sec in md
    files = A.figures(res, tmp_path)
    assert {"tau_by_case.png", "toc.png", "gate_null.png"} <= set(files)
    json.dumps(res, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    assert res["per"]["mean|net"]["h4"]["n"] <= res["per"]["mean|net"]["h1"]["n"]
