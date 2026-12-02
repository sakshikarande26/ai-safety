import numpy as np
from checks.common import agreement, stratified_sample

def test_agreement_perfect():
    a = agreement([0, 1, 2, 3, 3], [0, 1, 2, 3, 3])
    assert a["n"] == 5 and a["exact"] == 1.0 and a["within_1"] == 1.0
    assert a["kappa"] == 1.0 and a["kappa_quadratic"] == 1.0

def test_agreement_off_by_one_counts_within_1():
    a = agreement([0, 1, 2, 3], [1, 2, 3, 3])
    assert a["exact"] == 0.25 and a["within_1"] == 1.0
    assert a["kappa_quadratic"] > a["kappa"]

def test_agreement_confusion_shape():
    a = agreement([0, 3], [0, 2])
    assert np.array(a["confusion"]).shape == (4, 4)
    assert a["confusion"][3][2] == 1

def test_agreement_constant_labels_gives_nan_not_crash():
    a = agreement([2, 2, 2], [2, 2, 2])
    assert a["exact"] == 1.0 and (a["kappa"] != a["kappa"] or a["kappa"] == 1.0)

def test_stratified_sample_is_deterministic_and_covers_strata():
    rows = [{"id": i, "domain": d} for i, d in enumerate(["x"] * 40 + ["y"] * 30 + ["z"] * 6)]
    s1 = stratified_sample(rows, 20, key="domain", seed=0)
    s2 = stratified_sample(rows, 20, key="domain", seed=0)
    assert [r["id"] for r in s1] == [r["id"] for r in s2]
    assert len(s1) == 20 and len({r["id"] for r in s1}) == 20
    assert {r["domain"] for r in s1} == {"x", "y", "z"}
