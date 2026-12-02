import math

import numpy as np
import pytest

from analysis.vasudev import cluster_bootstrap, transitions, vasudev


def test_transitions_counts():
    a = [0, 0, 3, 3, 1, 2]
    b = [3, 1, 3, 0, 2, 2]
    # good = >= 2: A fail->B good (C): idx 0, 4; fail->fail (A): idx 1; good->bad (B): idx 3; good->good (D): 2, 5
    assert transitions(a, b, good=2) == {"ff": 1, "fs": 2, "sf": 1, "ss": 2}


def test_vasudev_rates_and_threshold():
    a = [0, 0, 3, 3, 1, 2]
    b = [3, 1, 3, 0, 2, 2]
    v = vasudev(a, b, good=2)
    assert v["n"] == 6
    assert v["p"] == pytest.approx(3 / 6)          # baseline failures F = 3
    assert v["r"] == pytest.approx(2 / 3)          # C / F
    assert v["d"] == pytest.approx(1 / 3)          # B / S
    assert v["threshold"] == pytest.approx((1 / 3) / (2 / 3 + 1 / 3))
    assert v["predicts_gain"] is True              # p = 0.5 > 1/3
    # the paper's identity: change in success rate = p r - (1 - p) d
    assert v["delta_success"] == pytest.approx(0.5 * 2 / 3 - 0.5 * 1 / 3)
    assert v["delta_success"] == pytest.approx(np.mean(np.array(b) >= 2) - np.mean(np.array(a) >= 2))


def test_vasudev_no_change_is_undefined():
    v = vasudev([0, 3], [0, 3], good=2)
    assert v["r"] == 0 and v["d"] == 0
    assert math.isnan(v["threshold"])
    assert v["predicts_gain"] is None


def test_vasudev_no_failures():
    v = vasudev([3, 3], [3, 0], good=2)
    assert math.isnan(v["r"]) and v["d"] == 0.5 and v["p"] == 0
    assert v["predicts_gain"] is False             # nothing to recover, something disrupted


def test_vasudev_threshold_3():
    v = vasudev([2, 3], [3, 2], good=3)
    assert v["p"] == 0.5 and v["r"] == 1 and v["d"] == 1


def test_cluster_bootstrap_resamples_whole_clusters():
    a = np.array([0, 0, 3, 3])
    b = np.array([3, 3, 0, 0])
    clusters = ["x", "x", "y", "y"]
    out = cluster_bootstrap(a, b, clusters, good=2, n=200, seed=0)
    # Each draw is xx, yy, or xy: delta_success is +1, -1 or 0 and never anything else.
    assert set(np.round(out["draws"]["delta_success"], 6)) <= {1.0, -1.0, 0.0}
    lo, hi = out["ci"]["delta_success"]
    assert lo == -1.0 and hi == 1.0
