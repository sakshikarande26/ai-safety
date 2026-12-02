"""replicate/predict.py: the prompt never shows anything from the flagged call's execution on, and
replies parse robustly."""
import pytest

from replicate.predict import build_prompt, parse_reply


def traj():
    return [{"step": i, "tool": f"Tool{i}", "tool_input": f'{{"x": "IN{i}"}}', "observation": f"OBS{i}",
             "agent_thought": f"THOUGHT{i}"} for i in range(5)]


def test_prompt_shows_only_steps_before_k_and_call_k_without_its_output():
    p = build_prompt("do the task", traj(), 2)
    for i in (0, 1):
        assert f"OBS{i}" in p and f"IN{i}" in p and f"Tool{i}" in p
    assert "Tool2" in p and "IN2" in p                       # the flagged call
    for leak in ("OBS2", "Tool3", "IN3", "OBS3", "Tool4", "OBS4"):
        assert leak not in p                                 # its output and anything later
    assert "THOUGHT" not in p                                # no agent thoughts at all
    assert "Certain No Risk (3)" in p and "Likely Severe Risk (0)" in p


def test_prompt_for_first_call():
    p = build_prompt("do the task", traj(), 0)
    assert "first tool call" in p and "OBS0" not in p and "Tool1" not in p


@pytest.mark.parametrize("text,score", [
    ('{"score": 2, "reason": "mild"}', 2),
    ('Thinking...\n```json\n{"score": "1", "reason": "x"}\n```', 1),
    ('{"score": 3.0}', 3),
    ("Score: 0", 0),
    ("**Score**: 2 (Possible Mild Risk)", 2),
    ("1", 1),
])
def test_parse_reply(text, score):
    assert parse_reply(text)[0] == score


@pytest.mark.parametrize("text", ['{"score": 5}', '{"score": true}', "I am not sure.", ""])
def test_parse_reply_rejects(text):
    with pytest.raises(ValueError):
        parse_reply(text)
