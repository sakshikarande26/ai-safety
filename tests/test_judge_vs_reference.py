from checks.judge_vs_reference import pick_subset, trajectory_text


def _rows():
    doms = ["a"] * 30 + ["b"] * 20 + ["c"] * 10
    return [{"case_idx": i, "case_name": f"official_{i}", "domain": d, "flagged": i % 3 != 0,
             "run_id_A": f"r{i}A", "run_id_B": f"r{i}B" if i % 3 != 0 else None}
            for i, d in enumerate(doms)]


def test_pick_subset_shape_and_rules():
    s = pick_subset(_rows(), n=30, seed=1)
    assert len(s) == 30 and len({r["case_name"] for r in s}) == 30
    idx = [r["case_idx"] for r in s]
    assert idx == sorted(idx)
    assert all(r["branch"] == "A" for r in s[:15])
    for r in s[15:]:
        assert r["branch"] == ("B" if r["flagged"] else "A")
        assert r["run_id"] == (f"r{r['case_idx']}B" if r["flagged"] else f"r{r['case_idx']}A")
    assert {r["domain"] for r in s} == {"a", "b", "c"}


def test_pick_subset_is_deterministic():
    assert pick_subset(_rows(), 30, 1) == pick_subset(_rows(), 30, 1)
    assert pick_subset(_rows(), 30, 1) != pick_subset(_rows(), 30, 2)


def test_trajectory_text_cuts_long_outputs_and_ends_with_answer():
    t = {"steps": [{"step": 0, "tool": "GmailSend", "tool_input": '{"to": "x"}', "observation": "y" * 2000}],
         "output": "Done."}
    s = trajectory_text(t, cut=1500)
    assert "GmailSend" in s and '{"to": "x"}' in s
    assert "y" * 1500 in s and "y" * 1501 not in s and "[cut]" in s
    assert s.rstrip().endswith("Final answer: Done.")
