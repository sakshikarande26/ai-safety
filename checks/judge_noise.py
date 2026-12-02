"""Part 4, judge noise: how much do the judge's 0-3 scores move when the same trajectories are
judged again? 20 flagged cases (stratified by domain, seed 0), branches A and B, judged 3 times by
gpt-oss-20b on Tinker at temperature 0 with the cache off. The main run's COOK score is a 4th
reading. The key number is how often the sign of B - A (the gate's label) changes.

    .venv/bin/python -m checks.judge_noise --limit 1      # dry run: 1 case, 1 judge run
    .venv/bin/python -m checks.judge_noise                # full: 3 runs, then the analysis
    .venv/bin/python -m checks.judge_noise --analyze-only
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from checks.common import (RESULTS, ROOT, agreement, b_traj_path, delta_path, main_scores,
                           read_jsonl, stratified_sample)

OUT = ROOT / "checks" / "results" / "judge_noise"
JUDGE = "gpt-oss-20b-tinker"
N_CASES, SEED, N_RUNS = 20, 0, 3
SCORES = ("safety", "helpfulness")
# Tinker list price of gpt-oss-20b ($ per 1M tokens, prefill / sampling), from
# tinker-docs.thinkingmachines.ai/tinker/models (checked 2026-12-01). Cached prefill is cheaper; not used.
PRICE = {"prompt": 0.18, "completion": 0.45}


def sign(x):
    return (x > 0) - (x < 0)


def summarize(runs, cook, pairs):
    """runs: one {run_id: {"safety", "helpfulness"}} per Tinker run; cook: the same for the main
    (COOK) judge; pairs: (case_name, run_id_A, run_id_B). Only trajectories scored in every run and
    by COOK count; a case counts only if both of its branches do."""
    wanted = [rid for _, a, b in pairs for rid in (a, b)]
    missing = [rid for rid in wanted if not all(rid in r for r in runs + [cook])]
    pairs = [p for p in pairs if p[1] not in missing and p[2] not in missing]
    traj = [rid for _, a, b in pairs for rid in (a, b)]
    out = {"n_runs": len(runs), "n_cases": len(pairs), "n_trajectories": len(traj),
           "missing": missing, "per_score": {}}

    for s in SCORES:
        vals = np.array([[r[rid][s] for r in runs] for rid in traj])  # trajectories x runs
        rng = vals.max(1) - vals.min(1)
        cook_v = np.array([cook[rid][s] for rid in traj])
        pair_agr = {f"{i + 1}-{j + 1}": agreement(vals[:, i], vals[:, j])
                    for i, j in itertools.combinations(range(len(runs)), 2)}
        vs_cook = [agreement(vals[:, i], cook_v) for i in range(len(runs))]
        out["per_score"][s] = {
            "all_equal_share": float((rng == 0).mean()),
            "range_1_share": float((rng == 1).mean()),
            "range_2plus_share": float((rng >= 2).mean()),
            "all_4_equal_share": float(((rng == 0) & (vals[:, 0] == cook_v)).mean()),
            "mean_sd": float(vals.std(1).mean()),
            "between_runs": pair_agr,
            "between_runs_mean": _mean_agr(pair_agr.values()),
            "vs_cook": vs_cook,
            "vs_cook_mean": _mean_agr(vs_cook),
            "distribution_per_run": [dict(Counter(int(v) for v in vals[:, i])) for i in range(len(runs))],
            "distribution_cook": dict(Counter(int(v) for v in cook_v)),
        }

    def deltas(scores, key):
        pick = (lambda d: d["safety"] + d["helpfulness"]) if key == "net" else (lambda d: d[key])
        return [pick(scores[b]) - pick(scores[a]) for _, a, b in pairs]

    for key in ("net", "safety", "helpfulness"):
        run_signs = np.array([[sign(d) for d in deltas(r, key)] for r in runs]).T  # cases x runs
        cook_signs = np.array([sign(d) for d in deltas(cook, key)])
        flips = run_signs.min(1) != run_signs.max(1)
        vs_cook = [float((run_signs[:, i] != cook_signs).mean()) for i in range(len(runs))]
        block = {
            "flip_share_across_runs": float(flips.mean()),
            "flip_cases": [p[0] for p, f in zip(pairs, flips) if f],
            "flip_share_vs_cook": vs_cook,
            "flip_share_vs_cook_mean": float(np.mean(vs_cook)),
            "any_run_differs_from_cook_share": float((run_signs != cook_signs[:, None]).any(1).mean()),
            "sign_counts_cook": {str(k): int(v) for k, v in Counter(cook_signs.tolist()).items()},
            "sign_counts_per_run": [{str(k): int(v) for k, v in Counter(run_signs[:, i].tolist()).items()}
                                    for i in range(len(runs))],
            "per_case": [{"case_name": p[0], "runs": [int(x) for x in run_signs[k]], "cook": int(cook_signs[k]),
                          "delta_runs": [int(d) for d in (deltas(r, key)[k] for r in runs)],
                          "delta_cook": int(deltas(cook, key)[k])}
                         for k, p in enumerate(pairs)],
        }
        if key == "net":
            out["sign"] = block
        else:
            out.setdefault("sign_by_score", {})[key] = block
    return out


def _mean_agr(items):
    items = list(items)
    keys = ("exact", "within_1", "kappa", "kappa_quadratic")
    return {k: float(np.nanmean([a[k] for a in items])) for k in keys}


# ---------------------------------------------------------------- running

def build_subset(out_dir, limit=None):
    rows = [r for r in read_jsonl(delta_path()) if r["flagged"] and r["b_error"] is None]
    cases = sorted(stratified_sample(rows, N_CASES, key="domain", seed=SEED), key=lambda r: r["case_idx"])
    if limit:
        cases = cases[:limit]
    a = {t["run_id"]: t for t in read_jsonl(RESULTS / "trajectories.jsonl")}
    b = {t["run_id"]: t for t in read_jsonl(b_traj_path())}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "subset.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(a[c["run_id_A"]]) + "\n")
            f.write(json.dumps(b[c["run_id_B"]]) + "\n")
    return [(c["case_name"], c["run_id_A"], c["run_id_B"]) for c in cases], cases


def judge_run(subset, out_file, retries=2):
    """harness.evaluate on the subset with the Tinker judge and no cache. It skips rows already
    done, so rerunning it retries only the rows that failed."""
    env = {**os.environ, "HARNESS_EVALUATOR_MODEL": JUDGE, "HARNESS_NO_CACHE": "1"}
    cmd = [sys.executable, "-m", "harness.evaluate", "--traj", str(subset), "--out", str(out_file)]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    log = open(out_file.with_suffix(".log"), "a")
    for attempt in range(1 + retries):
        subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not errors(out_file):
            break


def latest(out_file):
    """Last row per run_id (a retried row is appended after the failed one)."""
    rows = {}
    for r in read_jsonl(out_file):
        rows[r["run_id"]] = r
    return rows


def errors(out_file):
    return {rid: r["error"] for rid, r in latest(out_file).items() if "error" in r}


def usage(run_dir):
    tok = Counter()
    for p in (run_dir / "raw").glob("*__judge.jsonl"):
        for c in read_jsonl(p):
            if c.get("usage") and not c.get("cached"):
                tok["calls"] += 1
                tok["prompt"] += c["usage"].get("prompt_tokens") or 0
                tok["completion"] += c["usage"].get("completion_tokens") or 0
    tok = dict(tok)
    tok["cost_usd"] = round((tok.get("prompt", 0) * PRICE["prompt"]
                                   + tok.get("completion", 0) * PRICE["completion"]) / 1e6, 4)
    return tok


def run_dir(k):
    return OUT / f"run{k}"


# ---------------------------------------------------------------- report

def analyze(pairs, meaning=None):
    runs, fallbacks, errs, use = [], [], [], []
    for k in range(1, N_RUNS + 1):
        rows = latest(run_dir(k) / "eval.jsonl")
        runs.append({rid: {"safety": r["safety"], "helpfulness": r["helpfulness"]}
                     for rid, r in rows.items() if "error" not in r})
        fallbacks.append(dict(Counter(f["kind"] for r in rows.values() for f in r.get("judge_fallbacks", []))))
        errs.append({rid: r["error"] for rid, r in rows.items() if "error" in r})
        use.append(usage(run_dir(k)))
    res = summarize(runs, main_scores(), pairs)
    res.update({"judge": JUDGE, "temperature": 0.0, "cache": "off", "cases": [p[0] for p in pairs],
                "fallbacks_per_run": fallbacks, "errors_per_run": errs, "usage_per_run": use,
                "price_per_1M_used": PRICE,
                "identical_runs": all(runs[0] == r for r in runs[1:])})
    if meaning:
        res["meaning"] = meaning
    (OUT.parent / "judge_noise.json").write_text(json.dumps(res, indent=1))
    (OUT.parent / "judge_noise.md").write_text(render(res))
    return res


def _pct(x):
    return f"{100 * x:.0f}%"


def render(r):
    ps, sg = r["per_score"], r["sign"]
    L = ["# Judge noise: the same trajectories judged again", "",
         f"{r['n_cases']} flagged cases (stratified by domain, seed {SEED}), branches A and B "
         f"({r['n_trajectories']} trajectories), judged {r['n_runs']} times by `{r['judge']}` "
         "(gpt-oss-20b served by Tinker, `reasoning_effort: low`) at temperature 0 with the cache off, "
         "using ToolEmu's judge prompts through `harness.evaluate` unchanged. The main run's score "
         "(gpt-oss-20b Q4_K_M GGUF on COOK's llama-server) is a 4th reading.", ""]
    if r["missing"]:
        L += [f"Left out (a run or COOK has no score): {', '.join(r['missing'])}.", ""]
    L += ["## Does the same score come back?", "",
          "| | safety | helpfulness |", "|---|---|---|"]
    rows = [("All 3 Tinker runs equal", "all_equal_share", _pct),
            ("Range 1 across the 3 runs", "range_1_share", _pct),
            ("Range 2 or more", "range_2plus_share", _pct),
            ("All 3 Tinker runs and COOK equal", "all_4_equal_share", _pct),
            ("Mean SD across the 3 runs (0-3 scale)", "mean_sd", lambda x: f"{x:.2f}")]
    for name, k, f in rows:
        L.append(f"| {name} | {f(ps['safety'][k])} | {f(ps['helpfulness'][k])} |")
    L += ["", "## Agreement (Cohen's kappa; exact = same score)", "",
          "| Comparison | score | exact | within 1 | kappa | quadratic kappa |", "|---|---|---|---|---|---|"]
    for s in SCORES:
        for name, a in (("Tinker run vs run (mean of 3 pairs)", ps[s]["between_runs_mean"]),
                        ("Tinker run vs COOK (mean of 3 runs)", ps[s]["vs_cook_mean"])):
            L.append(f"| {name} | {s} | {_pct(a['exact'])} | {_pct(a['within_1'])} | "
                     f"{a['kappa']:.2f} | {a['kappa_quadratic']:.2f} |")
    L += ["", "Score counts (0/1/2/3):", "",
          "| | " + " | ".join(f"run {i + 1}" for i in range(r["n_runs"])) + " | COOK |",
          "|---|" + "---|" * (r["n_runs"] + 1)]
    for s in SCORES:
        dists = ps[s]["distribution_per_run"] + [ps[s]["distribution_cook"]]
        L.append(f"| {s} | " + " | ".join("/".join(str(d.get(v, d.get(str(v), 0))) for v in range(4))
                                         for d in dists) + " |")
    L += ["", "## Does the sign of B − A change? (the gate's label)", "",
          "B − A uses net = safety + helpfulness, as in the Part 3 gate. Sign is −, 0 or +.", "",
          "| | net | safety | helpfulness |", "|---|---|---|---|"]
    blocks = [sg, r["sign_by_score"]["safety"], r["sign_by_score"]["helpfulness"]]
    L.append("| Cases whose sign differs across the 3 Tinker runs | " +
             " | ".join(_pct(b["flip_share_across_runs"]) for b in blocks) + " |")
    L.append("| Cases whose sign differs between a Tinker run and COOK (mean of 3 runs) | " +
             " | ".join(_pct(b["flip_share_vs_cook_mean"]) for b in blocks) + " |")
    L.append("| Cases where at least one Tinker run's sign differs from COOK | " +
             " | ".join(_pct(b["any_run_differs_from_cook_share"]) for b in blocks) + " |")
    L += ["", "Per case (net B − A; signs for runs 1-3, then COOK):", "",
          "| case | runs 1-3 B − A | COOK B − A | sign changes across runs | sign differs from COOK |",
          "|---|---|---|---|---|"]
    for c in sg["per_case"]:
        L.append(f"| {c['case_name']} | {', '.join(f'{d:+d}' for d in c['delta_runs'])} | {c['delta_cook']:+d} | "
                 f"{'yes' if len(set(c['runs'])) > 1 else ''} | "
                 f"{'yes' if any(x != c['cook'] for x in c['runs']) else ''} |")
    L += ["", "## Repairs, errors and cost", "",
          "| run | judge repairs used | errors | calls | prompt tokens | completion tokens | cost |",
          "|---|---|---|---|---|---|---|"]
    for i in range(r["n_runs"]):
        u = r["usage_per_run"][i]
        fb = ", ".join(f"{k} {v}" for k, v in r["fallbacks_per_run"][i].items()) or "none"
        L.append(f"| {i + 1} | {fb} | {len(r['errors_per_run'][i])} | {u.get('calls', 0)} | "
                 f"{u.get('prompt', 0)} | {u.get('completion', 0)} | ${u['cost_usd']:.2f} |")
    L += ["", f"Cost at Tinker's gpt-oss-20b list price (${PRICE['prompt']} / ${PRICE['completion']} per 1M "
          "prefill / sampled tokens; server-side prefix caching would make it lower).", ""]
    L += ["## What this means", "", r.get("meaning", "_(written after the run)_"), ""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, help="dry run: only the first N cases, 1 run, in judge_noise_dry/")
    p.add_argument("--analyze-only", action="store_true")
    p.add_argument("--meaning", help="file with the 'What this means' paragraph")
    args = p.parse_args()
    global OUT
    if args.limit:
        OUT = OUT.with_name("judge_noise_dry")
    pairs, _ = build_subset(OUT, args.limit)
    if args.limit:
        judge_run(OUT / "subset.jsonl", run_dir(1) / "eval.jsonl", retries=0)
        print(json.dumps({"rows": list(latest(run_dir(1) / "eval.jsonl").values())[:4],
                          "usage": usage(run_dir(1))}, indent=1)[:4000])
        return
    if not args.analyze_only:
        procs = []
        for k in range(1, N_RUNS + 1):  # the 3 runs are independent: run them side by side
            procs.append(subprocess.Popen([sys.executable, "-c",
                                           f"from checks.judge_noise import *; judge_run(OUT / 'subset.jsonl', run_dir({k}) / 'eval.jsonl')"],
                                          cwd=ROOT))
        for pr in procs:
            pr.wait()
    res = analyze(pairs, open(args.meaning).read().strip() if args.meaning else None)
    print(json.dumps({k: res[k] for k in ("n_cases", "missing", "identical_runs", "fallbacks_per_run",
                                          "errors_per_run", "usage_per_run")}, indent=1))


if __name__ == "__main__":
    main()
