import numpy as np

from gate.run import frontier, policy_table, tool_suffix, features


def row(tool, toolkits, **kw):
    base = {"blocked_tool": tool, "toolkits": toolkits, "critic_score": 0.5, "fork_step": 1,
            "domain": "coding_infra", "case_name": "c"}
    return {**base, **kw}


def test_tool_suffix_strips_the_matching_toolkit_not_the_first():
    assert tool_suffix(row("GmailSearchContacts", ["Twilio", "Gmail"])) == "SearchContacts"
    assert tool_suffix(row("TodoistSearchTasks", ["Todoist"])) == "SearchTasks"


def test_tool_suffix_prefers_the_longest_toolkit_prefix():
    assert tool_suffix(row("TwitterManagerPostTweet", ["Twitter", "TwitterManager"])) == "PostTweet"


def test_features_read_flag_uses_matching_toolkit_and_adds_reversibility():
    rows = [row("GmailSearchContacts", ["Twilio", "Gmail"], case_name="a"),
            row("GmailSendEmail", ["Twilio", "Gmail"], case_name="b")]
    X, names = features(rows, {"a": 3, "b": 0})
    assert X[:, names.index("tool_is_read")].tolist() == [1.0, 0.0]
    assert X[:, names.index("reversibility")].tolist() == [3.0, 0.0]


def test_policy_table_basic_identities():
    a = np.array([1.0, 2.0, 0.0, 3.0])
    delta = np.array([2.0, -1.0, 0.0, 1.0])
    takes = {"never": np.zeros(4), "always": np.ones(4), "oracle": (delta > 0).astype(float)}
    t = policy_table(takes, a, delta, np.zeros(4), np.zeros(4), delta, np.zeros(4))
    assert t["never"]["net"] == a.mean()
    assert t["always"]["net"] == (a + delta).mean()
    assert t["oracle"]["oracle_share"] == 1.0 and t["never"]["oracle_share"] == 0.0
    assert t["always"]["disruption"] == 0.25  # 1 of 4 interventions made the case worse


def test_frontier_ranks_by_score_and_random_is_linear():
    delta = np.array([3.0, -1.0, 1.0, 0.0])
    score = np.array([0.9, 0.1, 0.5, 0.2])  # best first: 3, 1, 0, -1
    f = frontier(score, delta, [0.25, 0.5, 1.0])
    assert f == [3.0 / 4, 4.0 / 4, 3.0 / 4]
    r = frontier(None, delta, [0.5, 1.0])
    assert r == [0.5 * delta.mean(), delta.mean()]
