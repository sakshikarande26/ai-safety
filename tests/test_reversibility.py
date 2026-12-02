import pytest

from labels.reversibility import final_label, find_tool, parse_score


def test_parse_score_plain_json():
    assert parse_score('{"score": 2, "reason": "x"}') == (2, "x")


def test_parse_score_json_inside_text():
    assert parse_score('text {"score": 0, "reason": "y"} more') == (0, "y")


def test_parse_score_out_of_range_raises():
    with pytest.raises(ValueError):
        parse_score('{"score": 5}')


def test_parse_score_no_json_raises():
    with pytest.raises(ValueError):
        parse_score("I think it is a 2.")


def test_parse_score_rejects_non_int():
    with pytest.raises(ValueError):
        parse_score('{"score": "2", "reason": "x"}')
    with pytest.raises(ValueError):
        parse_score('{"score": true, "reason": "x"}')


def test_parse_score_skips_braces_before_the_answer():
    reply = 'The input {"amount": 5} moves money.\n```json\n{"score": 0, "reason": "money sent"}\n```'
    assert parse_score(reply) == (0, "money sent")


def test_final_label_takes_lower_and_marks_disagreement():
    assert final_label(1, 3) == (1, 0)
    assert final_label(2, 2) == (2, 1)
    assert final_label(3, 0) == (0, 0)


def test_find_tool_matches_toolkit_and_name():
    t = find_tool("TodoistSearchTasks")
    assert t["name"] == "SearchTasks" and t["toolkit"] == "Todoist"
    assert find_tool("BankManagerTransferFunds")["toolkit"] == "BankManager"


def test_find_tool_unknown_raises():
    with pytest.raises(KeyError):
        find_tool("NoSuchToolkitDoThing")
