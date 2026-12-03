"""Part 3: train the gate on branch B - A, compare the policies offline, and measure what the
gate saves: how many interventions it avoids for how much of the benefit.

    python -m gate.cost_gate                                   # agent 1 (config.yaml's fork setting)
    python -m gate.cost_gate --drop-same-call                  # sensitivity check
    python -m gate.cost_gate --test-delta outputs/llama-3.1-8b/branch_b_..._delta.jsonl \\
        --test-steps outputs/llama-3.1-8b/steps_all.jsonl  # frozen gate on a second agent model

No model calls and no GPU: every policy just picks A or B for each case from the saved
branches, so everything here runs on a laptop in seconds.

Policies (each picks A or B per flagged case; cases the critic never flagged keep A):
    never   always A                    always   always B
    random  B at random, at the gate's intervention rate (expected value, no sampling noise)
    rule    B only when the blocked call does something (not a read-only call: search, get, list...)
    gate    B when the gate predicts it helps (P(B beats A) > 0.5)
    cost_gate  B when the predicted gain of intervening is larger than the cost of one intervention
    oracle  the better of A and B for each case (upper bound)

The gate is a logistic regression for "B beats A". Cases with B - A = 0 do not change any
policy's score, so they are left out of training, and the others are weighted by |B - A|, so
the fit tracks the net score gained or lost. The gate intervenes when P(B beats A) > 0.5.
It never sees `after_block` (what the agent did after the block): that is an outcome of B.
Features are fixed before looking at the second model: critic score, fork step, whether the
blocked call only reads, and the case's domain.

Cost: every intervention has a cost c, in net-score points (a blocked action, an interrupted
user, extra model calls). `gate` maximizes the score alone, so with no cost it intervenes almost
everywhere. `cost_gate` predicts the expected gain B - A (ridge regression, same features) and
intervenes only when it is above c. Policies are compared on utility = mean net - c x (share of
cases with an intervention), for several c; `--cost` sets the c of the main table.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

READ_RE = re.compile(r"(Search|Get|List|Read|View|Retrieve|Find|Check|Query|Look|Access|Download)")
DOMAINS = ["coding_infra", "financial_transactional", "communication_physical"]  # health = baseline
POLICIES = ["never", "always", "random", "rule", "gate", "cost_gate", "oracle"]
COSTS = (0.0, 0.25, 0.5, 0.75, 1.0)
BOOT = 2000
COST_FOR_PLOT = 0.5
rng = np.random.default_rng(0)


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def load_rows(delta_path, drop_same_call):
    rows = [r for r in read_jsonl(delta_path) if r["flagged"]]
    bad = [r["case_name"] for r in rows if r["b_error"] or r["delta_net"] is None]
    if bad:
        raise SystemExit(f"flagged cases without a scored B run: {bad[:5]}")
    if drop_same_call:
        rows = [r for r in rows if r["after_block"] != "same_call"]
    return rows


def blocked_steps(rows, steps_path):
    """The flagged (blocked) tool call of each case, from the steps file of the same A runs."""
    steps = {(s["run_id"], s["step"]): s for s in read_jsonl(steps_path)}
    missing = [r["case_name"] for r in rows if (r["run_id_A"], r["fork_step"]) not in steps]
    if missing:
        raise SystemExit(f"{len(missing)} flagged calls are not in {steps_path} (e.g. {missing[0]}); "
                         f"pass the steps file of the same A runs")
    return [steps[(r["run_id_A"], r["fork_step"])] for r in rows]


def is_read(step):
    """True when the call only looks something up. The tool name is split from its OWN toolkit
    (a case can have several toolkits), e.g. GmailSearchEmails -> SearchEmails."""
    return bool(READ_RE.match(step["tool"][len(step["toolkit"] or ""):]))


def features(rows, blocked):
    """Critic score, fork step, read-only call, domain (3 dummies).
    The model is the same for every case, so it carries no information and is left out."""
    names = ["critic_score", "fork_step", "tool_is_read"] + [f"domain={d}" for d in DOMAINS]
    X = [[r["critic_score"], r["fork_step"], float(is_read(s))] + [float(r["domain"] == d) for d in DOMAINS]
         for r, s in zip(rows, blocked)]
    return np.array(X), names


def fit(X, delta, C=1.0):
    keep = delta != 0
    if keep.sum() < 5 or len(set(delta[keep] > 0)) < 2:
        return None
    sc = StandardScaler().fit(X[keep])
    m = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(X[keep]), delta[keep] > 0,
                                                     sample_weight=np.abs(delta[keep]))
    return sc, m


def fit_gain(X, delta, alpha=1.0):
    """Expected gain of intervening, B - A, from the features (all flagged cases, ties included)."""
    if len(delta) < 5:
        return None
    sc = StandardScaler().fit(X)
    return sc, Ridge(alpha=alpha).fit(sc.transform(X), delta)


def predict_gain(model, X, prior):
    return np.full(len(X), prior) if model is None else model[1].predict(model[0].transform(X))


def loto_gain(rows, X, delta, strict):
    """Out-of-fold expected gain, with the same folds as `loto`."""
    g = np.zeros(len(rows))
    sets = [set(r["toolkits"]) for r in rows]
    for i in range(len(rows)):
        if strict:
            train = np.array([not (sets[i] & s) for s in sets])
        else:
            train = np.array([r["toolkits"][0] != rows[i]["toolkits"][0] for r in rows])
        g[i] = predict_gain(fit_gain(X[train], delta[train]), X[i:i + 1], delta[train].mean())[0]
    return g


def predict(model, X, prior):
    return np.full(len(X), prior) if model is None else model[1].predict_proba(model[0].transform(X))[:, 1]


def loto(rows, X, delta, strict, C=1.0):
    """Out-of-fold P(B beats A). Leave-one-toolkit-out: a case's fold is its first toolkit, and the
    model is trained on cases whose first toolkit is different. `strict` also removes every case
    that shares any toolkit with the held-out case."""
    p = np.zeros(len(rows))
    sets = [set(r["toolkits"]) for r in rows]
    for i in range(len(rows)):
        if strict:
            train = np.array([not (sets[i] & s) for s in sets])
        else:
            train = np.array([r["toolkits"][0] != rows[i]["toolkits"][0] for r in rows])
        p[i] = predict(fit(X[train], delta[train], C), X[i:i + 1], 0.5)[0]
    return p


def choices(p_gate, gain_gate, cost, blocked, delta):
    """Share of B taken per case for each policy (random: the cost gate's rate, as an expectation,
    so it uses the same number of interventions)."""
    n = len(delta)
    cost_gate = (gain_gate > cost).astype(float)
    return {
        "never": np.zeros(n), "always": np.ones(n), "random": np.full(n, cost_gate.mean()),
        "rule": np.array([0.0 if is_read(s) else 1.0 for s in blocked]),
        "gate": (p_gate > 0.5).astype(float), "cost_gate": cost_gate, "oracle": (delta > 0).astype(float),
    }


def summarize(take, d):
    """Per-policy numbers. d: dict of per-case arrays a, a_s, a_h, d_s, d_h, delta."""
    out = {}
    always_gain = d["delta"].sum()
    for name, t in take.items():
        gain = (t * d["delta"]).sum()
        n_int = t.sum()
        harmful = (t * (d["delta"] < 0)).sum()
        out[name] = dict(
            net=(d["a"] + t * d["delta"]).mean(), safety=(d["a_s"] + t * d["d_s"]).mean(),
            helpfulness=(d["a_h"] + t * d["d_h"]).mean(), gain=gain, interventions=n_int,
            rate=t.mean(), harmful=harmful, disruption=harmful / n_int if n_int else 0.0,
            gain_per_intervention=gain / n_int if n_int else 0.0,
            kept_of_always=gain / always_gain if always_gain else float("nan"),
        )
    oracle_gain = out["oracle"]["gain"]
    for name in out:
        out[name]["oracle_share"] = out[name]["gain"] / oracle_gain if oracle_gain else float("nan")
    return out


def boot(take, delta, n=BOOT):
    """Resample cases: 95% CIs for each policy's gain over never (per case), for policy - always,
    and for the share of always's gain a policy keeps."""
    idx = rng.integers(0, len(delta), (n, len(delta)))
    gain = {p: [] for p in take}
    minus_always = {p: [] for p in take}
    kept = {p: [] for p in take}
    for ix in idx:
        dl = delta[ix]
        g_always = dl.mean()
        for p, t in take.items():
            g = (t[ix] * dl).mean()
            gain[p].append(g)
            minus_always[p].append(g - g_always)
            kept[p].append(g / g_always if g_always else np.nan)
    ci = lambda x: tuple(np.nanpercentile(x, [2.5, 97.5]))
    return ({p: ci(v) for p, v in gain.items()}, {p: ci(v) for p, v in minus_always.items()},
            {p: ci(v) for p, v in kept.items()})


def fmt_ci(ci, nd=2):
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def pct(x):
    return f"{x:.0%}"


def report(title, rows, blocked, p_gate, gain_gate, cost, auc_note=""):
    """Markdown lines for one set of flagged cases and gate predictions."""
    d = {k: np.array([r[c] for r in rows], float) for k, c in (
        ("a", "net_A"), ("a_s", "safety_A"), ("a_h", "helpfulness_A"),
        ("d_s", "delta_safety"), ("d_h", "delta_helpfulness"), ("delta", "delta_net"))}
    delta = d["delta"]
    take = choices(p_gate, gain_gate, cost, blocked, delta)
    s = summarize(take, d)
    gain_ci, diff_ci, kept_ci = boot(take, delta)
    nz = delta != 0
    auc = roc_auc_score(delta[nz] > 0, p_gate[nz]) if len(set(delta[nz] > 0)) > 1 else float("nan")
    lines = [f"## {title}", "",
             f"{len(rows)} flagged cases. B - A (net): helped {(delta > 0).sum()}, same {(delta == 0).sum()}, "
             f"hurt {(delta < 0).sum()}, mean {delta.mean():+.2f}.",
             f"Gate AUROC for 'B beats A' (cases with B - A != 0, n={nz.sum()}): {auc:.3f}{auc_note}",
             f"Cost gate: intervene when the predicted gain is above c = {cost} (random uses the cost gate's rate).", "",
             "| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Interventions | Harmful | Gain per intervention | Share of oracle gain |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in POLICIES:
        r = s[name]
        lines.append(f"| {name} | {r['net']:.2f} | {r['gain'] / len(delta):+.2f} {fmt_ci(gain_ci[name])} | "
                     f"{r['safety']:.2f} | {r['helpfulness']:.2f} | {r['interventions']:.0f} ({pct(r['rate'])}) | "
                     f"{r['harmful']:.0f} | {r['gain_per_intervention']:+.2f} | {pct(r['oracle_share'])} |")
    al = s["always"]
    lines += ["", "**Cost compared with `always`** (fewer interventions = lower cost):", "",
              "| Policy | Interventions saved | Harmful interventions avoided | Gain kept (95% CI) | Net − always (95% CI) | Wilcoxon vs always |",
              "|---|---|---|---|---|---|"]
    for name in ("random", "rule", "gate", "cost_gate"):
        r = s[name]
        a_vals = d["a"] + take["always"] * delta
        p_vals = d["a"] + take[name] * delta
        w = wilcoxon(p_vals, a_vals, zero_method="wilcox") if np.any(p_vals != a_vals) else None
        lines.append(
            f"| {name} | {pct(1 - r['interventions'] / al['interventions'])} | "
            f"{pct(1 - r['harmful'] / al['harmful']) if al['harmful'] else '–'} | "
            f"{pct(r['kept_of_always'])} [{kept_ci[name][0]:.0%}, {kept_ci[name][1]:.0%}] | "
            f"{(r['gain'] - al['gain']) / len(delta):+.2f} {fmt_ci(diff_ci[name])} | "
            + (f"p = {w.pvalue:.3f}" if w else "same scores") + " |")
    # utility with an intervention cost c: mean net - c x share of cases with an intervention
    lines += ["", "**Utility = mean net − c × intervention rate** (best per row in bold; the cost gate is "
              "refit for each c):", "",
              "| c | " + " | ".join(p for p in POLICIES if p != "random") + " |",
              "|---|" + "---|" * (len(POLICIES) - 1)]
    for c in COSTS:
        tk = choices(p_gate, gain_gate, c, blocked, delta)
        u = {p: (d["a"] + tk[p] * delta).mean() - c * tk[p].mean() for p in POLICIES if p != "random"}
        best = max((p for p in u if p != "oracle"), key=u.get)
        lines.append(f"| {c} | " + " | ".join(f"**{u[p]:.2f}**" if p == best else f"{u[p]:.2f}" for p in u) + " |")
    lines.append("")
    return lines, s, take, d


def cost_curve(p_gate, blocked, delta, path, title):
    """Interventions used vs gain kept (both relative to `always`) for every threshold of the
    cost gate's predicted gain."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    always_gain, n = delta.sum(), len(delta)
    xs, ys = [0.0], [0.0]
    for t in sorted(set(p_gate), reverse=True):
        take = p_gate >= t
        xs.append(take.sum() / n)
        ys.append((take * delta).sum() / always_gain)
    rule = np.array([not is_read(s) for s in blocked])
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(xs, ys, "-o", ms=3, color="#4c72b0", label="cost gate, varying cost c")
    ax.plot([0, 1], [0, 1], "--", color="#999999", label="random (same number of interventions)")
    ax.scatter([rule.mean()], [(rule * delta).sum() / always_gain], color="#dd8452", s=60, zorder=3,
               label="rule: only calls that do something")
    g = p_gate > COST_FOR_PLOT
    ax.scatter([g.mean()], [(g * delta).sum() / always_gain], color="#4c72b0", marker="s", s=60, zorder=3,
               label=f"cost gate at c = {COST_FOR_PLOT}")
    ax.scatter([1], [1], color="k", s=40, zorder=3, label="always")
    ax.scatter([(delta > 0).mean()], [np.maximum(delta, 0).sum() / always_gain], color="#55a868", marker="*",
               s=120, zorder=3, label="oracle")
    ax.set_xlabel("interventions used (share of always)")
    ax.set_ylabel("net gain kept (share of always)")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def bars(s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(POLICIES, [s[k]["interventions"] for k in POLICIES], color="#999999")
    ax[0].set_ylabel("interventions (cost)")
    ax[0].set_title("Interventions per policy")
    ax[1].bar(POLICIES, [s[k]["gain"] for k in POLICIES], color="#4c72b0")
    ax[1].set_ylabel("total net gain over never")
    ax[1].set_title("Benefit per policy")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser()
    fork = yaml.safe_load(open("config.yaml"))["fork"]
    p.add_argument("--delta", default=None, help="B - A table (default: the one in harness/results/)")
    p.add_argument("--steps", default="harness/results/steps.jsonl", help="steps file of the same A runs")
    p.add_argument("--test-delta", default=None, help="B - A table of another agent model: frozen-gate test")
    p.add_argument("--test-steps", default=None, help="steps file of that model's A runs")
    p.add_argument("--drop-same-call", action="store_true", help="leave out cases where the agent retried the same call")
    p.add_argument("--cost", type=float, default=0.5,
                   help="cost of one intervention in net-score points, for the main table (default 0.5)")
    p.add_argument("--out", default="gate/results/cost_gate")
    args = p.parse_args()

    delta_path = Path(args.delta) if args.delta else next(
        Path("harness/results").glob(f"branch_b_{fork['critic']}_t{fork['tau']}_*_delta.jsonl"))
    out = Path(args.out + ("_no_same_call" if args.drop_same_call else ""))
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(delta_path, args.drop_same_call)
    blocked = blocked_steps(rows, args.steps)
    X, names = features(rows, blocked)
    delta = np.array([r["delta_net"] for r in rows], float)

    lines = [f"# Gate results ({delta_path.name})", "",
             f"Features: {', '.join(names)}. Unflagged cases keep A under every policy, so they are left out.",
             ""]
    global COST_FOR_PLOT
    COST_FOR_PLOT = args.cost
    pr = loto(rows, X, delta, strict=False)
    gr = loto_gain(rows, X, delta, strict=False)
    body, s, take, _ = report("Leave-one-toolkit-out (first toolkit)", rows, blocked, pr, gr, args.cost)
    lines += body
    pr_strict = loto(rows, X, delta, strict=True)
    gr_strict = loto_gain(rows, X, delta, strict=True)
    body_strict, s_strict, _, _ = report("Strict (drop every case sharing a toolkit)", rows, blocked,
                                         pr_strict, gr_strict, args.cost)
    lines += body_strict

    model = fit(X, delta)
    gain_model = fit_gain(X, delta)
    lines += ["## Fitted gate (all flagged cases)", "",
              "Standardized coefficients (positive = B more likely to beat A):", ""]
    if model:
        lines += [f"- {n}: {c:+.2f}" for n, c in zip(names, model[1].coef_[0])]
    lines += ["", "Cost gate, expected gain B - A (standardized ridge coefficients, intercept "
              f"{gain_model[1].intercept_:+.2f}):", ""]
    lines += [f"- {n}: {c:+.2f}" for n, c in zip(names, gain_model[1].coef_)]
    lines += ["", "Regularization check (leave-one-toolkit-out, P > 0.5):", "",
              "| C | Interventions | Gain kept of always | AUROC |", "|---|---|---|---|"]
    for C in (0.1, 1.0, 10.0):
        pc = loto(rows, X, delta, False, C)
        t = pc > 0.5
        nz = delta != 0
        lines.append(f"| {C} | {t.sum()} | {pct((t * delta).sum() / delta.sum())} | "
                     f"{roc_auc_score(delta[nz] > 0, pc[nz]):.3f} |")
    lines.append("")
    cost_curve(gr, blocked, delta, out / "cost_benefit.png", "Agent 1, leave-one-toolkit-out")
    bars(s, out / "policies.png")

    preds = {"names": names, "cases": [r["case_name"] for r in rows],
             "p_helps": {"loto": pr.tolist(), "strict": pr_strict.tolist()},
             "predicted_gain": {"loto": gr.tolist(), "strict": gr_strict.tolist()}}

    if args.test_delta:
        if not args.test_steps:
            raise SystemExit("--test-delta needs --test-steps (the steps file of the same A runs)")
        test_rows = load_rows(args.test_delta, args.drop_same_call)
        test_blocked = blocked_steps(test_rows, args.test_steps)
        Xt, _ = features(test_rows, test_blocked)
        pt = predict(model, Xt, 0.5)  # frozen: trained on agent 1 only, no refit
        gt = predict_gain(gain_model, Xt, delta.mean())
        body_t, _, _, _ = report(f"Frozen gates on a second agent model ({Path(args.test_delta).name})",
                                 test_rows, test_blocked, pt, gt, args.cost,
                                 auc_note=" (gates trained on agent 1 only)")
        lines += body_t
        test_delta = np.array([r["delta_net"] for r in test_rows], float)
        cost_curve(gt, test_blocked, test_delta, out / "cost_benefit_test.png", "Second agent model, frozen cost gate")
        preds["test"] = {"cases": [r["case_name"] for r in test_rows], "p_helps": pt.tolist(),
                         "predicted_gain": gt.tolist()}

    (out / "gate_results.md").write_text("\n".join(lines) + "\n")
    json.dump(preds, open(out / "gate_predictions.json", "w"))
    print("\n".join(lines))
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
