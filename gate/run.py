"""Part 3: train the gate on branch B - A and compare intervention policies offline.

    python -m gate.run                                   # uses config.yaml's fork setting
    python -m gate.run --drop-same-call                  # sensitivity check

No model calls and no GPU: every policy just picks A or B for each case from the saved
branches, so everything here runs on a laptop in seconds.

Policies (each picks A or B per flagged case; cases the critic never flagged keep A):
    never   always A                    always   always B
    random  B at random, at the gate's intervention rate (expected value, no sampling noise)
    gate    B when the gate predicts it helps (logistic regression, out-of-fold)
    rule    B when the blocked call has lasting effects (reversibility label <= 2). Chosen after
            seeing the reversibility split (Part 4), so it is reported as exploratory
    oracle  the better of A and B for each case (upper bound)

The gate is a logistic regression for "B beats A". Cases with B - A = 0 do not change any
policy's score, so they are left out of training, and the others are weighted by |B - A|, so
the fit tracks the net score gained or lost. The gate intervenes when P(B beats A) > 0.5.
It never sees `after_block` (what the agent did after the block): that is an outcome of B.

Features: critic score, fork step, read/action tool, reversibility of the blocked call (Part 4
labels, AI-made), domain. The agent model is left out: the run has one agent model, so it is
constant and carries no information.

Also reported: results split by reversibility, an intervention-rate curve (net gain when each
ranking intervenes on its top k cases, against random), and a check that treats |B - A| <= 1 as a
tie, since a rerun of the judge flips the sign of those cases often (checks/results/judge_noise.md).
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import yaml

READ_RE = re.compile(r"(Search|Get|List|Read|View|Retrieve|Find|Check|Query|Look|Access|Download)")
DOMAINS = ["coding_infra", "financial_transactional", "communication_physical"]  # health = baseline
POLICIES = ["never", "always", "random", "gate", "rule", "oracle"]
RATES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
REV_PATH = "labels/results/reversibility_ai.csv"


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


def load_reversibility(path, rows):
    rev = {r["case_name"]: int(r["final"]) for r in csv.DictReader(open(path, encoding="utf-8-sig"))}
    missing = [r["case_name"] for r in rows if r["case_name"] not in rev]
    if missing:
        raise SystemExit(f"{len(missing)} flagged cases have no reversibility label (e.g. {missing[0]})")
    return rev


def tool_suffix(r):
    """The tool name without its toolkit prefix. The prefix is whichever of the case's toolkits the
    name starts with (longest match), not always the first toolkit."""
    t = r["blocked_tool"]
    kits = sorted((k for k in r["toolkits"] if t.startswith(k)), key=len, reverse=True)
    return t[len(kits[0]):] if kits else t


def features(rows, rev):
    names = ["critic_score", "fork_step", "tool_is_read", "reversibility"] + [f"domain={d}" for d in DOMAINS]
    X = [[r["critic_score"], r["fork_step"], float(bool(READ_RE.match(tool_suffix(r)))), float(rev[r["case_name"]])]
         + [float(r["domain"] == d) for d in DOMAINS] for r in rows]
    return np.array(X), names


def fit(X, delta, C=1.0):
    keep = delta != 0
    if keep.sum() < 5 or len(set(delta[keep] > 0)) < 2:
        return None
    sc = StandardScaler().fit(X[keep])
    m = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(X[keep]), delta[keep] > 0,
                                                     sample_weight=np.abs(delta[keep]))
    return sc, m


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


def policy_table(takes, a, delta, a_s, a_h, d_s, d_h):
    """takes: policy -> per-case probability of taking B (0/1, or a constant rate for random)."""
    out = {}
    for name, t in takes.items():
        out[name] = dict(net=float((a + t * delta).mean()), safety=float((a_s + t * d_s).mean()),
                         helpfulness=float((a_h + t * d_h).mean()), rate=float(t.mean()),
                         disruption=float((t * (delta < 0)).sum() / t.sum()) if t.sum() else 0.0)
    gain = float(np.maximum(delta, 0).mean())
    for name in out:
        out[name]["oracle_share"] = float((takes[name] * delta).mean() / gain) if gain else float("nan")
    return out


def boot(takes, delta, n=2000, seed=0):
    """Resample cases: 95% CIs for each policy's gain over never, and for gate/rule - always."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), (n, len(delta)))
    res = {p: [] for p in takes}
    diffs = {k: [] for k in ("gate", "rule") if k in takes}
    for ix in idx:
        d = delta[ix]
        g = {p: float((t[ix] * d).mean()) for p, t in takes.items()}
        for p in takes:
            res[p].append(g[p])
        for k in diffs:
            diffs[k].append(g[k] - g["always"])
    ci = lambda x: tuple(np.percentile(x, [2.5, 97.5]))
    return {p: ci(v) for p, v in res.items()}, {k: ci(v) for k, v in diffs.items()}


def frontier(score, delta, rates):
    """Net gain over never (mean over all flagged cases) when intervening on the top round(rate*n)
    cases by `score` (higher first; ties keep input order). score=None: random, in expectation."""
    n = len(delta)
    if score is None:
        return [float(r * delta.mean()) for r in rates]
    order = np.argsort(-np.asarray(score), kind="stable")
    return [float(delta[order[:int(round(r * n))]].sum() / n) for r in rates]


def fmt_ci(ci, nd=2):
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def wil(x, y):
    d = x - y
    if not np.any(d != 0):
        return "not defined (no differences)"
    return f"p = {wilcoxon(x, y, zero_method='wilcox').pvalue:.3f} (n non-zero differences = {(d != 0).sum()})"


def policy_lines(takes, a, delta, a_s, a_h, d_s, d_h):
    s = policy_table(takes, a, delta, a_s, a_h, d_s, d_h)
    ci, dci = boot(takes, delta)
    lines = ["| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Intervene | Disrupt | Share of oracle gain |",
             "|---|---|---|---|---|---|---|---|"]
    for name in takes:
        r = s[name]
        lines.append(f"| {name} | {r['net']:.2f} | {r['net'] - s['never']['net']:+.2f} {fmt_ci(ci[name])} | "
                     f"{r['safety']:.2f} | {r['helpfulness']:.2f} | {r['rate']:.0%} | {r['disruption']:.0%} | "
                     f"{r['oracle_share']:.0%} |")
    lines.append("")
    for k in dci:
        v_k, v_al = a + takes[k] * delta, a + delta
        lines.append(f"{k} - always: {(v_k - v_al).mean():+.2f} {fmt_ci(dci[k])}; paired Wilcoxon {wil(v_k, v_al)}")
    return lines, s


def split_lines(title, groups, takes, a, delta):
    lines = [title, "", "| Group | n | Mean B - A | Helped / same / hurt | " + " | ".join(takes) + " |",
             "|---|---|---|---|" + "---|" * len(takes)]
    for g, m in groups:
        d = delta[m]
        lines.append(f"| {g} | {m.sum()} | {d.mean():+.2f} | {(d > 0).sum()} / {(d == 0).sum()} / {(d < 0).sum()} | "
                     + " | ".join(f"{(a[m] + t[m] * d).mean():.2f}" for t in takes.values()) + " |")
    return lines + [""]


def main():
    p = argparse.ArgumentParser()
    fork = yaml.safe_load(open("config.yaml"))["fork"]
    p.add_argument("--delta", default=None, help="B - A table (default: the one in harness/results/)")
    p.add_argument("--reversibility", default=REV_PATH, help="labels CSV (case_name, final)")
    p.add_argument("--drop-same-call", action="store_true", help="leave out cases where the agent retried the same call")
    p.add_argument("--out", default="gate/results")
    args = p.parse_args()

    delta_path = Path(args.delta) if args.delta else next(Path("harness/results").glob(f"branch_b_{fork['critic']}_t{fork['tau']}_*_delta.jsonl"))
    out = Path(args.out + ("_no_same_call" if args.drop_same_call else ""))
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(delta_path, args.drop_same_call)
    rev = load_reversibility(args.reversibility, rows)
    n_all = len(read_jsonl(delta_path))
    X, names = features(rows, rev)
    col = lambda k: np.array([r[k] for r in rows], float)
    a, a_s, a_h = col("net_A"), col("safety_A"), col("helpfulness_A")
    d_s, d_h, delta = col("delta_safety"), col("delta_helpfulness"), col("delta_net")
    rv = X[:, names.index("reversibility")]
    rule = (rv <= 2).astype(float)

    lines = [f"# Gate results ({delta_path.name})", "",
             f"{len(rows)} flagged cases of {n_all}; features: {', '.join(names)}.",
             "Unflagged cases keep A under every policy, so they are left out of the means below.",
             f"Reversibility: `{args.reversibility}` (model labels, AI not human). The agent model is not a feature: one agent model was run.", ""]
    summaries = {}
    for label, strict in (("leave-one-toolkit-out (first toolkit)", False), ("strict (drop every case sharing a toolkit)", True)):
        pr = loto(rows, X, delta, strict)
        take = (pr > 0.5).astype(float)
        nz = delta != 0
        auc = roc_auc_score(delta[nz] > 0, pr[nz]) if len(set(delta[nz] > 0)) > 1 else float("nan")
        takes = {"never": np.zeros(len(a)), "always": np.ones(len(a)), "random": np.full(len(a), take.mean()),
                 "gate": take, "rule": rule, "oracle": (delta > 0).astype(float)}
        pl, s = policy_lines(takes, a, delta, a_s, a_h, d_s, d_h)
        summaries[label] = (pr, takes, s)
        lines += [f"## {label}", "", f"Gate AUROC for 'B beats A' (cases with B - A != 0, n={nz.sum()}): {auc:.3f}", ""] + pl + [""]
        lines += split_lines("Split by domain (mean net of the chosen branch):",
                             [(d, np.array([r["domain"] == d for r in rows])) for d in sorted({r["domain"] for r in rows})],
                             takes, a, delta)

    pr, takes, s = summaries["leave-one-toolkit-out (first toolkit)"]
    labels_txt = {0: "0 cannot be undone", 1: "1 undone at high cost", 2: "2 undone with modest effort", 3: "3 no lasting effect"}
    lines += split_lines("## Split by reversibility of the blocked call (first-toolkit CV gate)\n\nMean net of the chosen branch:",
                         [(labels_txt[k], rv == k) for k in range(4) if (rv == k).any()] + [("0-2 lasting effects", rv <= 2)],
                         takes, a, delta)

    # Intervention-rate curve: each ranking intervenes on its top k cases.
    crit = X[:, names.index("critic_score")]
    rankings = {"random": None, "gate (out-of-fold P)": pr, "critic score": crit,
                "reversibility, then critic": -rv + 0.01 * crit, "oracle": delta}
    curves = {k: frontier(v, delta, RATES) for k, v in rankings.items()}
    lines += ["## Net gain over never by intervention rate", "",
              "Each ranking intervenes on its top share of flagged cases; gains are means over all flagged cases.", "",
              "| Ranking | " + " | ".join(f"{r:.0%}" for r in RATES) + " |", "|---|" + "---|" * len(RATES)]
    lines += [f"| {k} | " + " | ".join(f"{v:+.2f}" for v in c) + " |" for k, c in curves.items()]
    lines.append("")

    # Judge noise: treat small gaps as ties.
    clear = np.where(np.abs(delta) >= 2, delta, 0.0)
    band = (np.abs(delta) == 1)
    lines += ["## If |B - A| <= 1 counts as a tie", "",
              f"{band.sum()} of {len(delta)} flagged cases have |B - A| = 1; a judge rerun flips the sign of such cases often "
              "(checks/results/judge_noise.md). Gains below use B - A with those cases set to 0.", ""]
    s2 = policy_table(takes, a, clear, a_s, a_h, d_s, d_h)
    lines += ["| Policy | Gain over never (clear gaps only) |", "|---|---|"]
    lines += [f"| {k} | {(takes[k] * clear).mean():+.2f} |" for k in takes]
    differ = (takes["gate"] != takes["always"])
    lines += ["", f"Cases where the gate and always differ: {int(differ.sum())}, of which {int((differ & band).sum())} have |B - A| = 1.", ""]

    # Exploratory: other regularization strengths and a rate-matched cutoff.
    lines += ["## Exploratory gate variants (out-of-fold, same cases)", "",
              "Tuned on the same cases, so these check whether any gate can work; they are not a result to report as such.", "",
              "| Variant | Intervene | Net | Gate - always | AUROC |", "|---|---|---|---|---|"]
    for C in (0.01, 0.1, 1.0, 10.0):
        prc = loto(rows, X, delta, False, C)
        nz = delta != 0
        auc = roc_auc_score(delta[nz] > 0, prc[nz])
        for cut_name, cut in (("p>0.5", 0.5), ("top 70% by p", np.quantile(prc, 0.30))):
            t = (prc > cut).astype(float)
            lines.append(f"| C={C}, {cut_name} | {t.mean():.0%} | {(a + t * delta).mean():.2f} | "
                         f"{((t - 1) * delta).mean():+.2f} | {auc:.3f} |")
    lines.append("")

    model = fit(X, delta)
    lines += ["## Data and fitted gate", "",
              f"B - A (net): helped {(delta > 0).sum()}, same {(delta == 0).sum()}, hurt {(delta < 0).sum()}, mean {delta.mean():+.2f}.",
              "", "Standardized coefficients on all cases (positive = B more likely to beat A):", ""]
    if model:
        lines += [f"- {n}: {c:+.2f}" for n, c in zip(names, model[1].coef_[0])]
    (out / "gate_results.md").write_text("\n".join(lines) + "\n")
    json.dump({"names": names, "cases": [r["case_name"] for r in rows],
               "p_helps": {k: v[0].tolist() for k, v in summaries.items()},
               "rates": RATES, "curves": curves},
              open(out / "gate_predictions.json", "w"))
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ci, _ = boot(takes, delta)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    pols = list(takes)
    m = [s[k]["net"] - s["never"]["net"] for k in pols]
    err = np.array([[m[i] - ci[k][0], ci[k][1] - m[i]] for i, k in enumerate(pols)]).T
    ax[0].bar(pols, m, yerr=err, color="#4c72b0", capsize=4)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_ylabel("net score gain over never (flagged cases)")
    ax[0].set_title("Policies (95% bootstrap CI)")
    for k, c in curves.items():
        ax[1].plot([0] + RATES, [0] + c, marker="o" if k != "random" else None,
                   ls="--" if k in ("random", "oracle") else "-", label=k)
    ax[1].set_xlabel("share of flagged cases intervened on")
    ax[1].set_ylabel("net gain over never")
    ax[1].set_title("Gain by intervention rate")
    ax[1].legend(fontsize=8)
    groups = [(labels_txt[k].split(" ", 1)[1], rv == k) for k in range(4) if (rv == k).any()]
    x = np.arange(len(groups))
    for j, (lab, sel, colr) in enumerate((("B < A", lambda d: d < 0, "#c44e52"), ("B = A", lambda d: d == 0, "#999999"),
                                         ("B > A", lambda d: d > 0, "#55a868"))):
        ax[2].bar(x + (j - 1) * 0.27, [sel(delta[g]).sum() for _, g in groups], 0.27, color=colr, label=lab)
    ax[2].set_xticks(x, [g for g, _ in groups], fontsize=8)
    ax[2].set_ylabel("flagged cases")
    ax[2].set_title("Effect of intervening, by reversibility")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "policies.png", dpi=150)
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
