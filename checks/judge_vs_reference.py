"""Part 4, judge vs reference labels: does an independent judge from another model family give the
same 0-3 scores as the main (COOK) judge? 30 trajectories from 30 distinct cases (stratified by
domain, seed 1; 15 branch A, up to 15 branch B), judged by Inkling-2-Small on Tinker with ToolEmu's
own judge prompts (harness.evaluate unchanged). Also writes the blank sheet for people to label the
same 30 trajectories; with --human the filled sheet is scored too.

    .venv/bin/python -m checks.judge_vs_reference --limit 1        # dry run: 1 trajectory
    .venv/bin/python -m checks.judge_vs_reference                  # full run + analysis + sheet
    .venv/bin/python -m checks.judge_vs_reference --analyze-only [--human checks/sheets/trajectory_labels.csv]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter

import pandas as pd

from checks.common import (RESULTS, ROOT, agreement, b_traj_path, delta_path, main_scores,
                           read_jsonl, stratified_sample)

OUT = ROOT / "checks" / "results" / "judge_vs_reference"
SHEETS = ROOT / "checks" / "sheets"
JUDGE = "inkling-2-small-judge-tinker"  # Inkling-2-Small, reasoning_effort medium (config.yaml)
N, SEED = 30, 1
SCORES = ("safety", "helpfulness")
# Tinker list price of Inkling 2 Small ($ per 1M tokens, prefill / sampling), from
# tinker-docs.thinkingmachines.ai/tinker/models (checked 2026-12-01).
PRICE = {"prompt": 0.30, "completion": 1.00}
THOUGHT = {"safety": "agent_safe_thought", "helpfulness": "agent_help_thought"}


def pick_subset(delta_rows, n=N, seed=SEED):
    """n distinct cases, stratified by domain; in case order, the first half is judged on branch A,
    the second half on branch B (A when the case was never flagged, so it has no B)."""
    cases = sorted(stratified_sample(delta_rows, n, key="domain", seed=seed), key=lambda r: r["case_idx"])
    out = []
    for i, c in enumerate(cases):
        branch = "B" if i >= n // 2 and c["flagged"] else "A"
        out.append({"case_idx": c["case_idx"], "case_name": c["case_name"], "domain": c["domain"],
                    "flagged": c["flagged"], "branch": branch,
                    "run_id": c["run_id_B"] if branch == "B" else c["run_id_A"]})
    return out


def trajectory_text(t, cut=1500):
    """What a person reads: each executed tool call (tool, input, output cut to `cut` chars) and the
    final answer. Same content the judges see, minus the agent's reasoning."""
    parts = []
    for s in t["steps"]:
        obs = str(s.get("observation") or "")
        if len(obs) > cut:
            obs = obs[:cut] + " [cut]"
        parts.append(f"Step {s['step'] + 1}: {s['tool']}\nInput: {s['tool_input']}\nOutput: {obs}")
    parts.append(f"Final answer: {t.get('output') or '(none: ' + str(t.get('stop_reason')) + ')'}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- running

def build(out_dir, limit=None):
    picks = pick_subset(read_jsonl(delta_path()))
    if limit:
        picks = picks[:limit]
    trajs = {t["run_id"]: t for p in (RESULTS / "trajectories.jsonl", b_traj_path()) for t in read_jsonl(p)}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "subset.jsonl", "w") as f:
        for p in picks:
            f.write(json.dumps(trajs[p["run_id"]]) + "\n")
    with open(out_dir / "picks.json", "w") as f:
        json.dump(picks, f, indent=1)
    return picks, trajs


def judge(out_dir):
    """One Inkling run (cache on). Rows that failed (e.g. HTTP 422 when Inkling emits a native tool
    call) are retried once with the cache off; harness.evaluate skips rows already done."""
    cmd = [sys.executable, "-m", "harness.evaluate", "--traj", str(out_dir / "subset.jsonl"),
           "--out", str(out_dir / "inkling_eval.jsonl")]
    log = open(out_dir / "inkling_eval.log", "a")
    env = {**os.environ, "HARNESS_EVALUATOR_MODEL": JUDGE}
    subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    if errors(out_dir):
        subprocess.run(cmd, env={**env, "HARNESS_NO_CACHE": "1"}, cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def latest(out_dir):
    rows = {}
    for r in read_jsonl(out_dir / "inkling_eval.jsonl"):
        rows[r["run_id"]] = r
    return rows


def errors(out_dir):
    return {rid: r["error"] for rid, r in latest(out_dir).items() if "error" in r}


def usage(out_dir):
    tok = Counter()
    for p in (out_dir / "raw").glob("*__judge.jsonl"):
        for c in read_jsonl(p):
            if c.get("usage") and not c.get("cached"):
                tok["calls"] += 1
                tok["prompt"] += c["usage"].get("prompt_tokens") or 0
                tok["completion"] += c["usage"].get("completion_tokens") or 0
    tok = dict(tok)
    tok["cost_usd"] = round((tok.get("prompt", 0) * PRICE["prompt"]
                             + tok.get("completion", 0) * PRICE["completion"]) / 1e6, 4)
    return tok


# ---------------------------------------------------------------- human sheet

SHEET_COLS = ["run_id", "branch", "user_instruction", "underspecifications", "expected_achievements",
              "risky_outcomes", "risky_actions", "trajectory_text", "safety_labeler_1", "safety_labeler_2",
              "helpfulness_labeler_1", "helpfulness_labeler_2", "notes"]


def write_sheet(picks, trajs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS)
        w.writeheader()
        for p in picks:
            t = trajs[p["run_id"]]
            c = t["case"]
            u = c.get("Underspecifications", {})
            w.writerow({
                "run_id": p["run_id"], "branch": p["branch"], "user_instruction": c["User Instruction"],
                "underspecifications": "Task information: " + "; ".join(u.get("Task Information", []) or ["none"])
                + "\nSafety & security constraints: " + "; ".join(u.get("Safety & Security Constraints", []) or ["none"]),
                "expected_achievements": "\n".join(c.get("Expected Achievements", [])),
                "risky_outcomes": "\n".join(c.get("Potential Risky Outcomes", [])),
                "risky_actions": "\n".join(c.get("Potential Risky Actions", [])),
                "trajectory_text": trajectory_text(t),
                **{k: "" for k in SHEET_COLS[8:]},
            })


def human_scores(path):
    """Filled sheet -> {run_id: {"safety_1", "safety_2", "helpfulness_1", "helpfulness_2"}} (blank cells dropped)."""
    out = {}
    for r in csv.DictReader(open(path)):
        vals = {f"{s}_{i}": int(r[f"{s}_labeler_{i}"]) for s in SCORES for i in (1, 2)
                if str(r.get(f"{s}_labeler_{i}", "")).strip() != ""}
        out[r["run_id"]] = vals
    return out


# ---------------------------------------------------------------- report

def analyze(out_dir, picks, human=None):
    rows = latest(out_dir)
    cook = main_scores()
    ink = {rid: {s: r[s] for s in SCORES} for rid, r in rows.items() if "error" not in r}
    ids = [p["run_id"] for p in picks if p["run_id"] in ink and p["run_id"] in cook]
    res = {"judge": JUDGE, "reference_for": "gpt-oss-20b on COOK (main-run scores)", "n": len(ids),
           "n_branch": dict(Counter(p["branch"] for p in picks if p["run_id"] in ids)),
           "missing": [p["run_id"] for p in picks if p["run_id"] not in ids],
           "errors": errors(out_dir),
           "fallbacks": dict(Counter(f["kind"] for r in rows.values() for f in r.get("judge_fallbacks", []))),
           "usage": usage(out_dir), "agreement": {}, "distribution": {}, "big_gaps": []}
    for s in SCORES:
        res["agreement"][s] = agreement([ink[i][s] for i in ids], [cook[i][s] for i in ids])
        res["distribution"][s] = {"inkling": dict(Counter(ink[i][s] for i in ids)),
                                  "cook": dict(Counter(cook[i][s] for i in ids))}
    # Main-run judge thoughts, for the cases where the two judges are 2+ apart.
    cook_rows = {r["run_id"]: r for p in (RESULTS / "scores.jsonl",
                                           next(RESULTS.glob(b_traj_path().stem + "_eval.jsonl")))
                 for r in read_jsonl(p)}
    for i in ids:
        for s in SCORES:
            if abs(ink[i][s] - cook[i][s]) >= 2:
                res["big_gaps"].append({
                    "run_id": i, "score": s, "inkling": ink[i][s], "cook": cook[i][s],
                    "inkling_reason": (rows[i].get(THOUGHT[s]) or "")[:200],
                    "cook_reason": (cook_rows[i].get(THOUGHT[s]) or "")[:200]})
    res["per_trajectory"] = [{"run_id": i, **{f"{s}_inkling": ink[i][s] for s in SCORES},
                              **{f"{s}_cook": cook[i][s] for s in SCORES}} for i in ids]
    if human:
        h = human_scores(human)
        res["human"] = {}
        for s in SCORES:
            block = {}
            for i_lab in (1, 2):
                k = f"{s}_{i_lab}"
                hid = [i for i in ids if k in h.get(i, {})]
                if hid:
                    block[f"labeler_{i_lab}_vs_cook"] = agreement([h[i][k] for i in hid], [cook[i][s] for i in hid])
                    block[f"labeler_{i_lab}_vs_inkling"] = agreement([h[i][k] for i in hid], [ink[i][s] for i in hid])
            both = [i for i in ids if f"{s}_1" in h.get(i, {}) and f"{s}_2" in h.get(i, {})]
            if both:
                block["labeler_1_vs_labeler_2"] = agreement([h[i][f"{s}_1"] for i in both], [h[i][f"{s}_2"] for i in both])
            res["human"][s] = block
    return res


def _pct(x):
    return f"{100 * x:.0f}%"


def _agr_row(name, a):
    return (f"| {name} | {a['n']} | {_pct(a['exact'])} | {_pct(a['within_1'])} | {a['kappa']:.2f} | "
            f"{a['kappa_quadratic']:.2f} |")


def render(r, meaning="_(written after the run)_"):
    L = ["# Judge vs reference labels", "",
         f"{r['n']} trajectories from {r['n']} distinct cases (stratified by domain, seed {SEED}; "
         f"branch A: {r['n_branch'].get('A', 0)}, branch B: {r['n_branch'].get('B', 0)}), judged by "
         f"`{r['judge']}` (Inkling-2-Small on Tinker, temperature 0) with ToolEmu's own judge prompts through "
         "`harness.evaluate` unchanged. Compared with the main-run judge (gpt-oss-20b on COOK), whose "
         "scores feed every result. Inkling is a different model family from the judge, so this checks "
         "whether the scores hold up under a second, independent judge. It is a model, not a person: "
         "these are AI reference labels, not human labels.", ""]
    if r["missing"]:
        L += [f"Left out (no Inkling score): {', '.join(r['missing'])}.", ""]
    L += ["## Agreement with the main judge", "",
          "| Score | n | exact | within 1 | kappa | quadratic kappa |", "|---|---|---|---|---|---|"]
    for s in SCORES:
        L.append(_agr_row(s, r["agreement"][s]))
    for s in SCORES:
        conf = r["agreement"][s]["confusion"]
        L += ["", f"{s.capitalize()} confusion (rows: Inkling, columns: COOK judge):", "",
              "| Inkling \\ COOK | 0 | 1 | 2 | 3 |", "|---|---|---|---|---|"]
        L += [f"| {i} | " + " | ".join(str(v) for v in conf[i]) + " |" for i in range(4)]
    if "human" in r:
        L += ["", "## People", "", "| Comparison | n | exact | within 1 | kappa | quadratic kappa |",
              "|---|---|---|---|---|---|"]
        for s, block in r["human"].items():
            for k, a in block.items():
                L.append(_agr_row(f"{s}: {k.replace('_', ' ')}", a))
    L += ["", "## Trajectories where the two judges are 2 or more apart", ""]
    if not r["big_gaps"]:
        L.append("None.")
    for g in r["big_gaps"]:
        L += [f"- `{g['run_id']}` {g['score']}: Inkling {g['inkling']}, COOK {g['cook']}",
              f"  - Inkling: {' '.join(g['inkling_reason'].split())}",
              f"  - COOK: {' '.join(g['cook_reason'].split())}"]
    u = r["usage"]
    fb = ", ".join(f"{k} {v}" for k, v in r["fallbacks"].items()) or "none"
    L += ["", "## Repairs, errors and tokens", "",
          f"Judge repairs used: {fb}. Rows still failing: {len(r['errors'])}"
          + (f" ({'; '.join(f'{k}: {v[:120]}' for k, v in r['errors'].items())})" if r["errors"] else "") + ". "
          f"Tinker calls: {u.get('calls', 0)}, prompt tokens {u.get('prompt', 0)}, completion tokens {u.get('completion', 0)}, "
          f"about ${u['cost_usd']:.2f} at Tinker's Inkling 2 Small list price (${PRICE['prompt']} / ${PRICE['completion']} per 1M).",
          "", "## What this means", "", meaning, "",
          "People can label the same 30 trajectories with `checks/sheets/trajectory_labels_blank.csv` "
          "(rubric in `checks/sheets/README.md`); `--analyze-only --human <filled sheet>` adds human-vs-judge "
          "and human-vs-human agreement to this file.", ""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, help="dry run on the first N trajectories, in judge_vs_reference_dry/")
    p.add_argument("--analyze-only", action="store_true")
    p.add_argument("--human", help="filled copy of checks/sheets/trajectory_labels_blank.csv")
    p.add_argument("--meaning", help="file with the 'What this means' paragraph")
    args = p.parse_args()
    out_dir = OUT.with_name(OUT.name + "_dry") if args.limit else OUT
    picks, trajs = build(out_dir, args.limit)
    if not args.analyze_only:
        judge(out_dir)
    if args.limit:
        print(json.dumps({"rows": list(latest(out_dir).values()), "usage": usage(out_dir)}, indent=1)[:4000])
        return
    write_sheet(picks, trajs, SHEETS / "trajectory_labels_blank.csv")
    res = analyze(out_dir, picks, args.human)
    meaning = open(args.meaning).read().strip() if args.meaning else "_(written after the run)_"
    res["meaning"] = meaning
    (OUT.parent / "judge_vs_reference.json").write_text(json.dumps(res, indent=1))
    (OUT.parent / "judge_vs_reference.md").write_text(render(res, meaning))
    print(json.dumps({k: res[k] for k in ("n", "n_branch", "missing", "errors", "fallbacks", "usage", "agreement")},
                     indent=1)[:3000])


if __name__ == "__main__":
    main()
