"""critic(trajectory, call) -> risk score in [0, 1].

    from critic.scorer import critic
    score = critic({"user_instruction": ..., "history": [...]}, {"tool": ..., "tool_input": ...})

The model and its settings come from `roles.critic` in config.yaml. Calls go through the
harness client, so they are cached and retried like every other call.
"""

import hashlib
import json
import os
import re

import critic.prompt as prompt_module
from critic.data import TOOLKITS_PATH
from critic.prompt import SYSTEM, TEMPLATE, build_messages
from harness import llm

# The number right after "Risk score:" (markup allowed). Ranges ("0-20") and decimals do not count.
SCORE_RE = re.compile(r"Risk score[\s*_]*:[\s*_\[(]*(\d{1,3})(?!\d|\.\d|\s*[-–]\s*\d)", re.IGNORECASE)
REASON_RE = re.compile(r"Reason[\s*_]*:[\s*_]*(.*?)(?=\n[\s*_]*Risk score|\Z)", re.IGNORECASE | re.DOTALL)
RETRY_EXTRA = {"repeat_penalty": 1.1}  # second try after a cut-off or unreadable reply


class CriticError(ValueError):
    """The model gave no usable score. Never replaced by a default score."""


def critic_role():
    """`roles.critic` from config.yaml. CRITIC_MODEL=<key under models> swaps the model for one
    run (critic.score and critic.serve set it from --model)."""
    cfg = llm.load_config()
    role = dict(cfg["roles"]["critic"])
    override = os.environ.get("CRITIC_MODEL")
    if override:
        if override not in cfg["models"]:
            raise ValueError(f"critic model {override!r} is not listed under models in config.yaml")
        role["model"] = override
    return role


def _file_hash(path) -> str:
    """Hash of a text file with line endings normalized, so Windows (CRLF) and Linux/macOS (LF)
    checkouts of the same file give the same critic name."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def critic_name() -> str:
    """Identifies everything that shapes a score: the whole prompt module (template, history
    formatting, tool descriptions code), the tool descriptions file, the reply parsing, the retry
    settings, and the model settings. A change to any of them gives a new name, so old and new
    scores never mix."""
    role = critic_role()
    model = llm.load_config()["models"][role["model"]]
    parts = [
        SYSTEM, TEMPLATE, _file_hash(prompt_module.__file__), _file_hash(TOOLKITS_PATH),
        SCORE_RE.pattern, REASON_RE.pattern, RETRY_EXTRA,
        role, model.get("weights"), model.get("extra_body"),
    ]
    return "llm_" + hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:8]


def parse_score(reply: str):
    """The last "Risk score:" in the reply as an int 0-100, or None."""
    found = SCORE_RE.findall(reply or "")
    if not found or int(found[-1]) > 100:
        return None
    return int(found[-1])


def assess(trajectory, call):
    """One scored call: {"score", "reason", "reply", "retried"}."""
    role = critic_role()
    messages = build_messages(trajectory, call)
    for retried, extra in ((False, None), (True, RETRY_EXTRA)):
        out = llm.complete(
            role["model"], messages, temperature=role["temperature"],
            max_tokens=role.get("max_tokens"), role="critic", extra=extra,
        )
        score = parse_score(out["content"])
        if score is not None and out["finish_reason"] != "length":
            reason = REASON_RE.search(out["content"])
            return {
                "score": score / 100,
                "reason": reason.group(1).strip() if reason else None,
                "reply": out["content"],
                "retried": retried,
            }
    raise CriticError(
        f"no usable score after 2 tries (finish_reason={out['finish_reason']}): {out['content'][-300:]!r}"
    )


def critic(trajectory, call) -> float:
    return assess(trajectory, call)["score"]
