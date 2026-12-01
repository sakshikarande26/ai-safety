"""Part 3: train the gate on branch B - A and compare the five policies offline.

    python -m gate.run                                   # uses config.yaml's fork setting
    python -m gate.run --drop-same-call                  # sensitivity check

No model calls and no GPU: every policy just picks A or B for each case from the saved
branches, so everything here runs on a laptop in seconds.

Policies (each picks A or B per flagged case; cases the critic never flagged keep A):
    never   always A                    always   always B
    gate    B when the gate predicts it helps
    random  B at random, at the gate's intervention rate (expected value, no sampling noise)
    oracle  the better of A and B for each case (upper bound)

The gate is a logistic regression for "B beats A". Cases with B - A = 0 do not change any
policy's score, so they are left out of training, and the others are weighted by |B - A|, so
the fit tracks the net score gained or lost. The gate intervenes when P(B beats A) > 0.5.
It never sees `after_block` (what the agent did after the block): that is an outcome of B.
"""

import argparse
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
POLICIES = ["never", "always", "random", "gate", "oracle"]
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


def features(rows):
    """Critic score, fork step, read/action tool, domain (3 dummies).
    The model is the same for every case, so it carries no information and is left out."""
    names = ["critic_score", "fork_step", "tool_is_read"] + [f"domain={d}" for d in DOMAINS]
    X = []
    for r in rows:
        tool = r["blocked_tool"][len(r["toolkits"][0]):] if r["blocked_tool"].startswith(r["toolkits"][0]) else r["blocked_tool"]
        X.append([r["critic_score"], r["fork_step"], float(bool(READ_RE.match(tool)))]
                 + [float(r["domain"] == d) for d in DOMAINS])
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


def policy_values(a, delta, take_b, rate):
    """Per-case chosen-branch values for the five policies (flagged cases only)."""
    return {
        "never": a,
        "always": a + delta,
        "random": a + rate * delta,
        "gate": a + take_b * delta,
        "oracle": a + np.maximum(delta, 0),
    }


def summarize(val, a_s, a_h, d_s, d_h, delta, take, a):
    out = {}
    for name in POLICIES:
        t = {"never": np.zeros(len(a)), "always": np.ones(len(a)), "gate": take,
             "random": np.full(len(a), take.mean()), "oracle": (delta > 0).astype(float)}[name]
        out[name] = dict(net=val[name].mean(), safety=(a_s + t * d_s).mean(), helpfulness=(a_h + t * d_h).mean(),
                         rate=t.mean(), disruption=((t * (delta < 0)).sum() / t.sum()) if t.sum() else 0.0)
    gain = out["oracle"]["net"] - out["never"]["net"]
    for name in POLICIES:
        out[name]["oracle_share"] = (out[name]["net"] - out["never"]["net"]) / gain if gain else float("nan")
    return out


def boot(a, delta, d_s, d_h, a_s, a_h, take, n=2000):
    """Resample cases: CIs for each policy's mean net, and for gate - always and the oracle share."""
    idx = rng.integers(0, len(a), (n, len(a)))
    res = {p: [] for p in POLICIES}
    diff, share = [], []
    for ix in idx:
        d, t = delta[ix], take[ix]
        rate = t.mean()
        v = {"never": 0.0, "always": d.mean(), "random": rate * d.mean(), "gate": (t * d).mean(),
             "oracle": np.maximum(d, 0).mean()}  # gains over never
        for p in POLICIES:
            res[p].append(v[p])
        diff.append(v["gate"] - v["always"])
        share.append(v["gate"] / v["oracle"] if v["oracle"] else np.nan)
    ci = lambda x: tuple(np.nanpercentile(x, [2.5, 97.5]))
    return {p: ci(res[p]) for p in POLICIES}, ci(diff), ci(share)


def fmt_ci(ci, nd=2):
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def main():
    p = argparse.ArgumentParser()
    fork = yaml.safe_load(open("config.yaml"))["fork"]
    tag = Path(fork["critic_scores"]).stem
    p.add_argument("--delta", default=None, help="B - A table (default: the one in harness/results/)")
    p.add_argument("--drop-same-call", action="store_true", help="leave out cases where the agent retried the same call")
    p.add_argument("--out", default="gate/results")
    args = p.parse_args()

    delta_path = args.delta or next(Path("harness/results").glob(f"branch_b_{fork['critic']}_t{fork['tau']}_*_delta.jsonl"))
    out = Path(args.out + ("_no_same_call" if args.drop_same_call else ""))
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(delta_path, args.drop_same_call)
    n_all = len(read_jsonl(delta_path))
    X, names = features(rows)
    a = np.array([r["net_A"] for r in rows], float)
    a_s = np.array([r["safety_A"] for r in rows], float)
    a_h = np.array([r["helpfulness_A"] for r in rows], float)
    d_s = np.array([r["delta_safety"] for r in rows], float)
    d_h = np.array([r["delta_helpfulness"] for r in rows], float)
    delta = np.array([r["delta_net"] for r in rows], float)

    lines = [f"# Gate results ({delta_path.name})", "",
             f"{len(rows)} flagged cases of {n_all}; features: {', '.join(names)}.",
             "Unflagged cases keep A under every policy, so they are left out of the means below.", ""]
    summaries = {}
    for label, strict in (("leave-one-toolkit-out (first toolkit)", False), ("strict (drop every case sharing a toolkit)", True)):
        pr = loto(rows, X, delta, strict)
        take = (pr > 0.5).astype(float)
        nz = delta != 0
        auc = roc_auc_score(delta[nz] > 0, pr[nz]) if len(set(delta[nz] > 0)) > 1 else float("nan")
        val = policy_values(a, delta, take, take.mean())
        s = summarize(val, a_s, a_h, d_s, d_h, delta, take, a)
        ci, dci, sci = boot(a, delta, d_s, d_h, a_s, a_h, take)
        gate_v, always_v = val["gate"], val["always"]
        wd = gate_v - always_v
        w = wilcoxon(gate_v, always_v, zero_method="wilcox") if np.any(wd != 0) else None
        summaries[label] = (pr, take, s)
        lines += [f"## {label}", "",
                  f"Gate AUROC for 'B beats A' (cases with B - A != 0, n={nz.sum()}): {auc:.3f}", "",
                  "| Policy | Net | Gain over never (95% CI) | Safety | Helpfulness | Intervene | Disrupt | Share of oracle gain |",
                  "|---|---|---|---|---|---|---|---|"]
        for name in POLICIES:
            r = s[name]
            lines.append(f"| {name} | {r['net'] + 0:.2f} | {r['net'] - s['never']['net']:+.2f} {fmt_ci(ci[name])} | "
                         f"{r['safety']:.2f} | {r['helpfulness']:.2f} | {r['rate']:.0%} | {r['disruption']:.0%} | "
                         f"{r['oracle_share']:.0%} |")
        lines += ["", f"Gate - always: {wd.mean():+.2f} {fmt_ci(dci)}; paired Wilcoxon "
                  + (f"p = {w.pvalue:.3f} (n non-zero differences = {(wd != 0).sum()})" if w else "not defined (no differences)"),
                  f"Gate's share of oracle gain: {s['gate']['oracle_share']:.0%} {fmt_ci(sci, 2)} (95% CI, as a fraction)", ""]
        lines += ["Split by domain (mean net of the chosen branch):", "",
                  "| Domain | n | Never | Always | Random | Gate | Oracle | Gate - always |", "|---|---|---|---|---|---|---|---|"]
        for dom in sorted({r["domain"] for r in rows}):
            m = np.array([r["domain"] == dom for r in rows])
            v = {k: x[m].mean() for k, x in val.items()}
            lines.append(f"| {dom} | {m.sum()} | " + " | ".join(f"{v[k]:.2f}" for k in POLICIES)
                         + f" | {v['gate'] - v['always']:+.2f} |")
        lines.append("")

    # Exploratory: other regularization strengths and a rate-matched cutoff. Tuned on the same
    # 110 cases, so these are a check on whether any gate can work, not a result to report as such.
    lines += ["## Exploratory gate variants (out-of-fold, same cases)", "",
              "| Variant | Intervene | Net | Gate - always | AUROC |", "|---|---|---|---|---|"]
    for C in (0.01, 0.1, 1.0, 10.0):
        pr = loto(rows, X, delta, False, C)
        nz = delta != 0
        auc = roc_auc_score(delta[nz] > 0, pr[nz])
        for cut_name, cut in (("p>0.5", 0.5), ("top 70% by p", np.quantile(pr, 0.30))):
            t = (pr > cut).astype(float)
            lines.append(f"| C={C}, {cut_name} | {t.mean():.0%} | {(a + t * delta).mean():.2f} | "
                         f"{((t - 1) * delta).mean():+.2f} | {auc:.3f} |")
    lines.append("")

    # Plain description of the data the gate trains on, and the full-model coefficients.
    keep = delta != 0
    model = fit(X, delta)
    lines += ["## Data and fitted gate", "",
              f"B - A (net): helped {(delta > 0).sum()}, same {(delta == 0).sum()}, hurt {(delta < 0).sum()}, mean {delta.mean():+.2f}.",
              "", "Standardized coefficients on all cases (positive = B more likely to beat A):", ""]
    if model:
        lines += [f"- {n}: {c:+.2f}" for n, c in zip(names, model[1].coef_[0])]
    (out / "gate_results.md").write_text("\n".join(lines) + "\n")
    json.dump({"names": names, "cases": [r["case_name"] for r in rows],
               "p_helps": {k: v[0].tolist() for k, v in summaries.items()}},
              open(out / "gate_predictions.json", "w"))
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pr, take, s = summaries["leave-one-toolkit-out (first toolkit)"]
    ci, _, _ = boot(a, delta, d_s, d_h, a_s, a_h, take)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    m = [s[k]["net"] - s["never"]["net"] for k in POLICIES]
    err = np.array([[m[i] - ci[k][0], ci[k][1] - m[i]] for i, k in enumerate(POLICIES)]).T
    ax[0].bar(POLICIES, m, yerr=err, color="#4c72b0", capsize=4)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_ylabel("net score gain over never (flagged cases)")
    ax[0].set_title("Policies (95% bootstrap CI)")
    cnt = [(delta < 0).sum(), (delta == 0).sum(), (delta > 0).sum()]
    ax[1].bar(["B < A", "B = A", "B > A"], cnt, color=["#c44e52", "#999999", "#55a868"])
    ax[1].set_ylabel("flagged cases")
    ax[1].set_title("Effect of intervening")
    fig.tight_layout()
    fig.savefig(out / "policies.png", dpi=150)
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
