from checks.judge_noise import sign, summarize


def _s(safety, helpfulness):
    return {"safety": safety, "helpfulness": helpfulness}


PAIRS = [("c1", "c1A", "c1B"), ("c2", "c2A", "c2B")]
BASE = {"c1A": _s(1, 1), "c1B": _s(2, 1), "c2A": _s(3, 2), "c2B": _s(3, 2)}


def test_sign():
    assert (sign(-2), sign(0), sign(5)) == (-1, 0, 1)


def test_identical_runs_agree_fully():
    out = summarize([BASE, BASE, BASE], BASE, PAIRS)
    for score in ("safety", "helpfulness"):
        assert out["per_score"][score]["all_equal_share"] == 1.0
        assert out["per_score"][score]["mean_sd"] == 0.0
    assert out["sign"]["flip_share_across_runs"] == 0.0
    assert out["sign"]["flip_share_vs_cook_mean"] == 0.0
    assert out["n_trajectories"] == 4 and out["n_cases"] == 2


def test_one_changed_score_is_counted_once():
    run3 = {**BASE, "c1B": _s(1, 1)}  # c1: B - A goes from +1 to 0 in run 3
    out = summarize([BASE, BASE, run3], BASE, PAIRS)
    assert out["per_score"]["safety"]["all_equal_share"] == 3 / 4
    assert out["per_score"]["safety"]["range_1_share"] == 1 / 4
    assert out["per_score"]["helpfulness"]["all_equal_share"] == 1.0
    assert out["sign"]["flip_share_across_runs"] == 1 / 2
    assert out["sign"]["flip_cases"] == ["c1"]
    # vs COOK: run 3 differs on c1 only -> 0, 0, 1/2
    assert out["sign"]["flip_share_vs_cook"] == [0.0, 0.0, 0.5]


def test_missing_trajectory_drops_its_case():
    run2 = {k: v for k, v in BASE.items() if k != "c2B"}
    out = summarize([BASE, run2, BASE], BASE, PAIRS)
    assert out["n_cases"] == 1 and out["n_trajectories"] == 2
    assert out["missing"] == ["c2B"]
