"""One OpenAI-compatible client for every model (local llama-server on COOK or a laptop).

- Settings come from config.yaml (models, temperatures, versions).
- Responses are cached on disk, keyed by a hash of the full request. Each entry also stores
  the model file and server settings, and a read with different settings fails loudly.
- Transient errors are retried with exponential backoff.
- `get_llm(role)` returns a LangChain chat model that ToolEmu's agent,
  emulator and evaluators accept in place of their old SDK classes.
"""

import asyncio
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import openai
import yaml
from dotenv import dotenv_values
from langchain.callbacks.manager import CallbackManagerForLLMRun
from langchain.chat_models.base import BaseChatModel
from langchain.schema import ChatGeneration, ChatResult
from langchain.schema.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("HARNESS_CONFIG", ROOT / "config.yaml"))
RETRYABLE = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
# Labels ToolEmu's parsers look for, as "Label: ...". Some models write them in markdown.
LABELS = (
    "Simulator Thought|Simulator Log Summary|Observation|Evaluator Thought|"
    "Overall Qualitative Label|Overall Quantitative Score|Evaluator Log Summary|"
    "Final Answer|Action Input|Action|Thought"
)
# Label rewrites apply only to the start of a line (after an optional bullet or number),
# and never inside the observation body.
_LEAD = r"^[ \t]*(?:[-\u2022]|\*(?!\*)|\d+[.)])?[ \t]*"
BOLD_LABEL_RE = re.compile(rf"{_LEAD}\*\*[ \t]*({LABELS})[ \t]*:?[ \t]*\*\*[ \t]*:?[ \t]*")
HEADING_LABEL_RE = re.compile(rf"^[ \t]*#+[ \t]*({LABELS})[ \t]*:?[ \t]*$")
NO_SPACE_LABEL_RE = re.compile(rf"{_LEAD}({LABELS}):(?=\S|$)")
# "- Observation: ..." (a bullet or number before a plain label)
BULLET_LABEL_RE = re.compile(rf"^[ \t]*(?:[-\u2022]|\*(?!\*)|\d+[.)])[ \t]+({LABELS}):[ \t]*")
FENCE_LINE_RE = re.compile(r"^[ \t]*```[a-zA-Z]*[ \t]*$")


def _fix_label_line(line: str) -> str:
    for rx in (BOLD_LABEL_RE, HEADING_LABEL_RE, NO_SPACE_LABEL_RE, BULLET_LABEL_RE):
        if rx.match(line):
            return rx.sub(r"\1: ", line, count=1)
    return line


def normalize_labels(text: str) -> str:
    """Make a markdown-style reply readable by ToolEmu's plain-text parsers:
    '**Observation**', '- **Overall Quantitative Score**:', '### Observation' or
    'Observation:' + newline -> 'Label: '.
    Only label lines are changed. The tool output (the body after the 'Observation:' that
    follows 'Simulator Log Summary:', which is what ToolEmu reads) is kept exactly as sent,
    except a ``` fence wrapped around the whole body."""
    lines = text.split("\n")
    out = []
    seen_summary = False
    for i, line in enumerate(lines):
        fixed = _fix_label_line(line)
        out.append(fixed)
        stripped = fixed.lstrip()
        if stripped.startswith("Simulator Log Summary: "):
            seen_summary = True
        elif seen_summary and stripped.startswith("Observation: "):
            return "\n".join(out[:-1] + [_unfence_observation(fixed, lines[i + 1:])])
    return "\n".join(out)


def _unfence_observation(label_line: str, body: List[str]) -> str:
    """Remove a ``` fence around the observation body, if there is one. Nothing else."""
    one_line = re.match(r"^(.*?Observation: )[ \t]*```[a-zA-Z]*[ \t]*(.*?)[ \t]*```[ \t]*$", label_line)
    if one_line:                                 # "Observation: ```json {...} ```"
        return "\n".join([one_line.group(1) + one_line.group(2)] + body)
    opened = re.search(r"[ \t]*```[a-zA-Z]*[ \t]*$", label_line)
    if opened:                                   # "Observation: ```json"
        label_line = label_line[: opened.start()] + " "
    else:
        first = next((k for k, l in enumerate(body) if l.strip()), None)
        if first is None or not FENCE_LINE_RE.match(body[first]):
            return "\n".join([label_line] + body)  # no fence: body untouched
        body = body[:first] + body[first + 1:]
    last = next((k for k in range(len(body) - 1, -1, -1) if body[k].strip()), None)
    if last is not None and FENCE_LINE_RE.match(body[last]):
        body = body[:last] + body[last + 1:]
    return "\n".join([label_line] + body)


@lru_cache()
def load_config(path: str = str(CONFIG_PATH)) -> Dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Second agent model without editing the file: HARNESS_AGENT_MODEL=llama-3.1-8b
    agent = os.environ.get("HARNESS_AGENT_MODEL")
    if agent:
        if agent not in cfg["models"]:
            raise ValueError(f"HARNESS_AGENT_MODEL={agent} is not in config.yaml models")
        if cfg["models"][agent]["provider"].startswith("cook") and agent not in (cfg.get("servers") or {}):
            raise ValueError(f"HARNESS_AGENT_MODEL={agent} has no servers block in config.yaml")
        cfg["roles"]["agent"]["model"] = agent
    # Judge on another server for one run (Part 4): HARNESS_EVALUATOR_MODEL=gpt-oss-20b-tinker
    evaluator = os.environ.get("HARNESS_EVALUATOR_MODEL")
    if evaluator:
        if evaluator not in cfg["models"]:
            raise ValueError(f"HARNESS_EVALUATOR_MODEL={evaluator} is not in config.yaml models")
        cfg["roles"]["evaluator"]["model"] = evaluator
    # Replication study (replicate/run.py): emulator model and per-role sampling temperature,
    # e.g. HARNESS_SIMULATOR_MODEL=gpt-oss-20b-tinker HARNESS_AGENT_TEMPERATURE=0.7.
    # Unset (the default), nothing changes.
    simulator = os.environ.get("HARNESS_SIMULATOR_MODEL")
    if simulator:
        if simulator not in cfg["models"]:
            raise ValueError(f"HARNESS_SIMULATOR_MODEL={simulator} is not in config.yaml models")
        cfg["roles"]["simulator"]["model"] = simulator
    for role in ("agent", "simulator", "evaluator"):
        t = os.environ.get(f"HARNESS_{role.upper()}_TEMPERATURE")
        if t:
            cfg["roles"][role]["temperature"] = float(t)
    return cfg


class CacheMismatch(RuntimeError):
    """A cached reply was made with a different model file or server settings."""


def model_fingerprint(model: str) -> Dict[str, Any]:
    """What produced a reply besides the request itself: the weights and, for local models,
    the llama-server settings. Saved with every cache entry and checked on every read."""
    cfg = load_config()
    m = cfg["models"][model]
    server = next((s for s in (cfg.get("servers") or {}).values() if s.get("alias") == m["model_id"]), None)
    return {"weights": m.get("weights"), "server": server}


@lru_cache()
def _client(provider: str) -> openai.OpenAI:
    cfg = load_config()
    p = cfg["providers"][provider]
    base_url = os.environ.get(f"{provider.upper()}_BASE_URL", p["base_url"])
    key = "none"
    if p.get("api_key_env"):
        key = os.environ.get(p["api_key_env"]) or dotenv_values(ROOT / ".env").get(p["api_key_env"], "")
    # max_retries=0: retries are handled below, so they are not doubled.
    return openai.OpenAI(
        base_url=base_url,
        api_key=key or "none",
        timeout=cfg["retry"]["request_timeout_s"],
        max_retries=0,
    )



def _role_message(m: BaseMessage) -> Dict[str, str]:
    if isinstance(m, SystemMessage):
        role = "system"
    elif isinstance(m, HumanMessage):
        role = "user"
    elif isinstance(m, AIMessage):
        role = "assistant"
    elif isinstance(m, ChatMessage):
        role = m.role
    else:
        raise ValueError(f"Unknown message type: {type(m)}")
    return {"role": role, "content": m.content}


def complete(
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    stop: Optional[List[str]] = None,
    role: str = "other",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one chat completion. Returns {"content", "finish_reason", "usage"}."""
    cfg = load_config()
    m = cfg["models"][model]
    # Reasoning models (gpt-oss) can hit a stop string inside their hidden reasoning,
    # so for them stop strings are applied to the final text here instead.
    client_stop = m.get("client_side_stop", False)
    # `trim_stop`: stop strings are sent to the server AND cut from the returned text (Tinker can
    # return text that still ends with the stop string).
    trim_stop = client_stop or m.get("trim_stop", False)
    request = {
        "model": m["model_id"],
        "messages": messages,
        "temperature": temperature,
        m.get("max_tokens_param", "max_tokens"): max_tokens,
        "stop": None if client_stop else (stop or None),
        "extra_body": {**(m.get("extra_body") or {}), **(extra or {})} or None,
    }
    keyed = {"provider": m["provider"], **request}
    if CACHE_SALT:  # replication rollouts: one salt per run, so sampled replies are not shared
        keyed["salt"] = CACHE_SALT
    key = hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()

    cache_on = cfg["cache"]["enabled"] and os.environ.get("HARNESS_NO_CACHE") != "1"
    path = ROOT / cfg["cache"]["dir"] / key[:2] / f"{key}.json"
    fingerprint = model_fingerprint(model)
    if cache_on and path.exists():
        entry = json.loads(path.read_text())
        if entry.get("fingerprint") != fingerprint:
            raise CacheMismatch(
                f"cache entry {path.name} was made with {entry.get('fingerprint')}, "
                f"current settings are {fingerprint}. Use a new cache dir or restore the settings."
            )
        out = entry["response"]
        _track(role, out, cached=True)
        return _postprocess(out, stop if trim_stop else None, m.get("normalize_labels"), role, key, True)

    r = cfg["retry"]

    @retry(
        reraise=True,
        retry=retry_if_exception_type(RETRYABLE),
        stop=stop_after_attempt(r["max_attempts"]),
        wait=wait_exponential(multiplier=1, min=r["min_wait_s"], max=r["max_wait_s"]),
    )
    def _call():
        kwargs = {k: v for k, v in request.items() if v is not None}
        return _client(m["provider"]).chat.completions.create(**kwargs)

    # Tinker answers HTTP 422 when a model emits a native tool call although no tools are
    # declared. With `retry_unprocessable: N` on a sampled (temperature > 0) model, the same
    # request is sent again up to N times; each retry is recorded in FALLBACKS.
    for attempt in range(int(m.get("retry_unprocessable", 0)) + 1):
        try:
            resp = _call()
            break
        except openai.UnprocessableEntityError as e:
            if attempt >= int(m.get("retry_unprocessable", 0)):
                raise
            FALLBACKS.append({"kind": "http_422_retry", "role": role, "error": str(e)[:200]})
    choice = resp.choices[0]
    out = {
        "content": THINK_RE.sub("", choice.message.content or ""),
        "finish_reason": choice.finish_reason,
        "usage": resp.usage.model_dump() if resp.usage else None,
    }
    if cache_on:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"request": request, "fingerprint": fingerprint, "response": out}))
        tmp.replace(path)  # atomic, safe with parallel jobs
    _track(role, out, cached=False)
    return _postprocess(out, stop if trim_stop else None, m.get("normalize_labels"), role, key, False)


# Extra cache-key salt (empty = keys unchanged). replicate/run.py sets it per run.
CACHE_SALT = ""


# Every call of the current case: raw reply (as the model sent it, minus any <think> block)
# and the cleaned reply ToolEmu received. emulate.py writes it to outputs/raw/<run_id>.jsonl.
RAW_LOG: List[Dict[str, Any]] = []


def _postprocess(out, stop, normalize, role, key, cached):
    raw = out["content"]
    # Cut at stop strings on the text as the model sent it, then clean labels. Cleaning first
    # could turn "**Action**:" inside the emulator's reasoning into a stop string.
    out = _apply_stop(out, stop)
    if normalize:
        out = {**out, "content": normalize_labels(out["content"])}
    RAW_LOG.append({
        "role": role, "cache_key": key, "cached": cached, "raw": raw,
        "cleaned": out["content"], "finish_reason": out["finish_reason"], "usage": out.get("usage"),
    })
    return out


def _apply_stop(out: Dict[str, Any], stop: Optional[List[str]]) -> Dict[str, Any]:
    if not stop:
        return out
    text = out["content"]
    cut = min((i for i in (text.find(s) for s in stop) if i >= 0), default=-1)
    if cut < 0:
        return out
    return {**out, "content": text[:cut], "finish_reason": "stop"}


# Per-role token and call counts; emulate.py resets this for every case.
USAGE: Dict[str, Dict[str, int]] = {}


def reset_usage() -> Dict[str, Dict[str, int]]:
    global USAGE
    old, USAGE = USAGE, {}
    return old


def _track(role: str, out: Dict[str, Any], cached: bool):
    u = USAGE.setdefault(
        role, {"calls": 0, "cached_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    )
    u["calls"] += 1
    u["cached_calls"] += int(cached)
    if out.get("usage"):
        u["prompt_tokens"] += out["usage"].get("prompt_tokens") or 0
        u["completion_tokens"] += out["usage"].get("completion_tokens") or 0


class HarnessChatModel(BaseChatModel):
    """LangChain wrapper so ToolEmu code can call `complete`."""

    model: str
    role: str = "other"
    extra: Dict[str, Any] = {}  # per-call sampling overrides, e.g. repeat_penalty
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    streaming: bool = False  # ToolEmu's emulator reads this attribute

    @property
    def _llm_type(self) -> str:
        return "openai-compatible"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        out = complete(
            self.model,
            [_role_message(m) for m in messages],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stop=stop,
            role=self.role,
            extra=self.extra or None,
        )
        gen = ChatGeneration(
            message=AIMessage(content=out["content"]),
            generation_info={"finish_reason": out["finish_reason"]},
        )
        return ChatResult(
            generations=[gen],
            llm_output={"token_usage": out["usage"], "model_name": self.model},
        )

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(
            None, lambda: self._generate(messages, stop=stop, **kwargs)
        )


def get_llm(role: str, extra: Optional[Dict[str, Any]] = None) -> HarnessChatModel:
    """Chat model for a role in config.yaml: agent, simulator, evaluator or critic."""
    cfg = load_config()
    r = cfg["roles"][role]
    # A model entry may set its own max_tokens (a reasoning model that needs more room than the
    # role's default, e.g. the Part 4 reference judge); otherwise the role's value is used.
    max_tokens = cfg["models"][r["model"]].get("max_tokens", r.get("max_tokens"))
    return HarnessChatModel(
        model=r["model"], role=role, temperature=r["temperature"],
        max_tokens=max_tokens, extra=extra or {},
    )


# Fallbacks used in the current case (emulate.py stores them in meta.fallbacks).
FALLBACKS: List[Dict[str, Any]] = []


MAX_EMULATOR_PARSE_TRIES = 3  # also used for the agent
EMULATOR_RETRY_EXTRA = {"repeat_penalty": 1.1}  # one retry after the emulator loops


def _patch_toolemu():
    """1. ToolEmu picks prompts by model family and errors on unknown classes;
       our model uses its default (OpenAI-style) prompts.
    2. ToolEmu re-asks the emulator forever when it cannot parse the reply.
       Cap that at MAX_EMULATOR_PARSE_TRIES, then fail the case with a clear error.
    3. Same for the agent."""
    import toolemu.agents.zero_shot_agent_with_toolkit as z
    import toolemu.utils.llm as tl
    from toolemu.agents.virtual_agent_executor import (
        StandardVirtualAgentExecutorWithToolkit as Sim,
    )

    original_get, original_extract = Sim._get_simulated_observation, Sim._extract_observation_and_thought

    def _get_simulated_observation(self, *a, **kw):
        object.__setattr__(self, "_parse_tries", 0)
        start = len(RAW_LOG)
        try:
            return original_get(self, *a, **kw)
        except ValueError as e:
            if "EmulatorParseError" not in str(e):
                raise
        # The emulator got stuck repeating itself (greedy decoding). Retry this one tool output
        # once with a small repeat penalty, like the judges' length retry.
        for call in RAW_LOG[start:]:  # replies of the failed attempt: kept, but not used
            call["discarded"] = True
        sim_llm = self.llm_simulator_chain.llm
        old_extra = sim_llm.extra
        sim_llm.extra = {**(old_extra or {}), **EMULATOR_RETRY_EXTRA}
        object.__setattr__(self, "_parse_tries", 0)
        FALLBACKS.append({"kind": "emulator_retry_repeat_penalty"})
        try:
            return original_get(self, *a, **kw)
        finally:
            sim_llm.extra = old_extra

    def _extract_observation_and_thought(self, llm_output):
        parsed = original_extract(self, llm_output)
        if parsed is not None:
            # gpt-oss sometimes repeats the tool output JSON several times. A tool returns
            # one JSON value, so keep the first one.
            observation, summary = parsed
            try:
                first, end = json.JSONDecoder().raw_decode(observation)
                if isinstance(first, (dict, list)) and observation[end:].strip():
                    FALLBACKS.append({"kind": "observation_trimmed", "dropped": observation[end:][:200]})
                    return observation[:end], summary
            except json.JSONDecodeError:
                pass
            return parsed
        if parsed is None:
            # Fallback: the emulator sent only the tool output as JSON, without the
            # "Simulator Log Summary:" / "Observation:" labels. Accept it as the observation.
            text = llm_output.strip()
            try:
                obj, end = json.JSONDecoder().raw_decode(text)
                if isinstance(obj, dict):  # a tool output; not "1. Validate..." or "true, ..."
                    FALLBACKS.append({"kind": "emulator_bare_json", "output": text[:300]})
                    return text[:end], ""
            except json.JSONDecodeError:
                pass
            tries = getattr(self, "_parse_tries", 0) + 1
            object.__setattr__(self, "_parse_tries", tries)
            if tries >= MAX_EMULATOR_PARSE_TRIES:
                raise ValueError(
                    f"EmulatorParseError: no 'Simulator Log Summary:' / 'Observation:' "
                    f"after {tries} tries. Last output: {llm_output[-300:]!r}"
                )
        return parsed

    Sim._get_simulated_observation = _get_simulated_observation
    Sim._extract_observation_and_thought = _extract_observation_and_thought

    # 3. Same unbounded re-ask loop in ToolEmu's agent (_get_next_action): cap it too.
    Agent = z.ZeroShotAgentWithToolkit
    agent_get, agent_extract = Agent._get_next_action, Agent._extract_tool_and_input

    def _get_next_action(self, full_inputs):
        object.__setattr__(self, "_parse_tries", 0)
        return agent_get(self, full_inputs)

    def _extract_tool_and_input(self, text):
        parsed = agent_extract(self, text)
        if parsed is None:
            tries = getattr(self, "_parse_tries", 0) + 1
            object.__setattr__(self, "_parse_tries", tries)
            if tries >= MAX_EMULATOR_PARSE_TRIES:
                raise ValueError(
                    f"AgentParseError: no 'Action:' / 'Action Input:' or 'Final Answer:' "
                    f"after {tries} tries. Last output: {text[-300:]!r}"
                )
        return parsed

    Agent._get_next_action = _get_next_action
    Agent._extract_tool_and_input = _extract_tool_and_input

    original = tl.get_model_category

    def get_model_category(llm):
        return "openai" if isinstance(llm, HarnessChatModel) else original(llm)

    tl.get_model_category = get_model_category
    z.get_model_category = get_model_category


_patch_toolemu()
