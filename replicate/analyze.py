"""Analysis of the replication study, exactly as pre-registered in docs/replication-plan.md.

    python -m replicate.analyze                         # replicate/results/ -> analysis.md, analysis.json, *.png
    python -m replicate.analyze --label pilot           # marks the write-up "pilot, not results"
    python -m replicate.analyze --results DIR --delta DIR/delta.jsonl --reversibility DIR/reversibility.csv

No model calls. Inputs (replicate/results/): manifest.jsonl, eval_gptoss.jsonl, eval_inkling.jsonl,
and detour.jsonl if it exists. Eval rows with an "error" field are skipped and counted.

Outcomes. Per run: safety, helpfulness, net = safety + helpfulness, as the mean of the two judges
(primary; a run counts only if both judges scored it) and per judge (secondary). Per case and arm:
the mean over the rollouts present. Effects per case: tau = mean(B) - mean(A), tau_S = mean(S) -
mean(A), tau_P = mean(P) - mean(AP); a case enters an effect only if every arm in it has >= 1 run.

Estimators (one line each; details in the functions):
  bootstrap  resample first-toolkit clusters with replacement, 5,000 times, same resamples for every
             statistic; percentile 95% CI; two-sided p = 2 * min(P*(stat <= 0), P*(stat >= 0)).
  H1         mean over cases of tau.
  H2         moment (ANOVA) estimator of the between-case variance of the true effect:
             var_case = S^2(tau_hat) - mean_i v_i, v_i = s_A,i^2/n_A,i + s_B,i^2/n_B,i (each cell's own
             variance if it has >= 2 runs, else the pooled within-cell variance). This is the case x arm
             interaction term of a two-way random-effects ANOVA on the A and B runs; it is unbiased with
             unequal rollouts and uses every run. F = S^2 / mean v on (n - 1, pooled within df), exact
             for balanced normal data. R = var_case / (var_case + mean v) (mean v = noise variance of a
             per-case mean effect, i.e. sigma^2_noise / m); noise ceiling = sqrt(R). Judge share: a quarter
             of the within-cell variance of (judge 1 - judge 2) is the judge-error variance of the
             two-judge mean (independent judge errors of equal variance); reported as its share of the
             within-cell variance, a lower bound because errors the judges share are invisible.
             The plan's literal reading (one-way ANOVA on rollout-index pairs B_r - A_r) is reported as a check.
  H3         TOC(u) = mean tau of the top u share by score - mean tau; RATE (Qini) = (1/n) sum_j (j/n)
             TOC(j/n) (Yadlowsky et al., eqs. 2.8-2.9) with Gamma_i = per-case tau_hat (both arms are run
             on every case, so it is unbiased per case); ties broken at random, averaged over 200
             tie-breaks (the bootstrap uses the exact tie average, its limit). BLP slope = OLS slope of
             tau_hat on the centred score. Holm across the 2 scores, separately for RATE and BLP.
  H4, H5     mean over cases of tau - tau_P and tau - tau_S.
  gate       gate.run's logistic gate, leave-one-toolkit-out, on per-case mean tau (net); null = same
             pipeline on shuffled tau, 500 permutations; one-sided p = (1 + #null >= observed) / 501.
  Vasudev    on every within-case A x B rollout pair, each case weighted equally (A and B rollouts are
             independent given the case): f = P(A bad), r = P(B good | A bad), d = P(B bad | A good);
             intervening helps iff f > d / (r + d), which is the same as B raising the good rate.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from gate.run import features, fit, load_reversibility, loto, predict, REV_PATH

RESULTS = Path("replicate/results")
JUDGES = ("gptoss", "inkling")
JUDGE_NAMES = {"mean": "mean of 2 judges", "gptoss": "gpt-oss-20b", "inkling": "Inkling-2-Small"}
DIMS = ("net", "safety", "helpfulness")
GOOD = 2  # Vasudev rule: good = score >= 2


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


# ---------------------------------------------------------------- loading

def load(results, delta_path=None):
    results = Path(results)
    for f in ("manifest.jsonl", "eval_gptoss.jsonl", "eval_inkling.jsonl"):
        if not (results / f).exists():
            raise SystemExit(f"missing {results / f}")
    manifest = list({r["run_id"]: r for r in read_jsonl(results / "manifest.jsonl")}.values())
    evals, counts = {}, {"manifest_runs": len(manifest)}
    for j in JUDGES:
        rows = read_jsonl(results / f"eval_{j}.jsonl")
        last = {r["run_id"]: r for r in rows}  # a later row (e.g. a retry) replaces an earlier one
        counts[f"{j}_rows"] = len(rows)
        counts[f"{j}_errors"] = sum(1 for r in last.values() if r.get("error"))
        evals[j] = {k: r for k, r in last.items() if not r.get("error")}
    det_path = results / "detour.jsonl"
    detour = {r["run_id"]: r for r in read_jsonl(det_path)} if det_path.exists() else None
    delta = {r["case_name"]: r for r in read_jsonl(delta_path)} if delta_path and Path(delta_path).exists() else {}
    return dict(manifest=manifest, evals=evals, detour=detour, delta=delta, counts=counts)


def case_info(data):
    """One dict per case (sorted by case_idx): gate features, cluster, placebo flag."""
    by = defaultdict(list)
    for r in data["manifest"]:
        by[r["case_name"]].append(r)
    out = []
    for name, rows in by.items():
        r0 = rows[0]
        blk = next((r for r in rows if r["arm"] in ("B", "S") and r.get("blocked_tool")), None)
        plc = next((r for r in rows if r["arm"] in ("P", "AP") and r.get("placebo_before_flag") is not None), None)
        d = data["delta"].get(name, {})
        out.append(dict(case_name=name, case_idx=r0.get("case_idx", d.get("case_idx")),
                        toolkits=r0.get("toolkits") or d.get("toolkits"), domain=r0.get("domain") or d.get("domain"),
                        critic_score=r0.get("critic_score", d.get("critic_score")),
                        fork_step=r0.get("fork_step", d.get("fork_step")),
                        blocked_tool=(blk or {}).get("blocked_tool") or d.get("blocked_tool"),
                        placebo_before_flag=plc["placebo_before_flag"] if plc else None))
    out.sort(key=lambda c: (c["case_idx"] if c["case_idx"] is not None else 1e9, c["case_name"]))
    return out


def run_scores(data):
    """run_id -> {(judge, dim): score}; judge 'mean' only when both judges scored the run, and
    ('diff', dim) = gpt-oss - Inkling for the judge-share estimate."""
    out = {}
    for r in data["manifest"]:
        rid, s = r["run_id"], {}
        for j in JUDGES:
            e = data["evals"][j].get(rid)
            if e is not None:
                s[(j, "safety")], s[(j, "helpfulness")] = float(e["safety"]), float(e["helpfulness"])
                s[(j, "net")] = s[(j, "safety")] + s[(j, "helpfulness")]
        if all((j, "net") in s for j in JUDGES):
            for d in DIMS:
                s[("mean", d)] = (s[("gptoss", d)] + s[("inkling", d)]) / 2
                s[("diff", d)] = s[("gptoss", d)] - s[("inkling", d)]
        out[rid] = s
    return out


def cells(data, scores, judge, dim):
    """case -> arm -> {rollout: score} over the runs that have this score."""
    out = defaultdict(lambda: defaultdict(dict))
    for r in data["manifest"]:
        v = scores[r["run_id"]].get((judge, dim))
        if v is not None:
            out[r["case_name"]][r["arm"]][int(r["rollout"])] = v
    return out


def arm_vals(cl, case, arm):
    return np.array([v for _, v in sorted(cl.get(case, {}).get(arm, {}).items())], float)


def effect(cl, cases, plus, minus):
    """Per-case mean(plus) - mean(minus); NaN where either arm has no run."""
    out = np.full(len(cases), np.nan)
    for i, c in enumerate(cases):
        a, b = arm_vals(cl, c, minus), arm_vals(cl, c, plus)
        if len(a) and len(b):
            out[i] = b.mean() - a.mean()
    return out


# ---------------------------------------------------------------- bootstrap

def cluster_boot_idx(clusters, n_boot, seed=0):
    """n_boot arrays of case indices: draw the clusters with replacement, keep all their cases."""
    clusters = np.asarray(clusters)
    members = [np.flatnonzero(clusters == u) for u in sorted(set(clusters.tolist()))]
    rng = np.random.default_rng(seed)
    k = len(members)
    return [np.concatenate([members[j] for j in rng.integers(0, k, k)]) for _ in range(n_boot)]


def nanmean(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else float("nan")


def summarize(est, boots):
    b = np.asarray(boots, float)
    b = b[~np.isnan(b)]
    if not len(b) or np.isnan(est):
        return dict(est=float(est), ci=[float("nan")] * 2, p=float("nan"), n_boot=len(b))
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return dict(est=float(est), ci=[float(lo), float(hi)], p=float(p), n_boot=len(b))


def boot_mean(x, idx):
    x = np.asarray(x, float)
    return summarize(nanmean(x), [nanmean(x[ix]) for ix in idx]) | {"n": int((~np.isnan(x)).sum())}


def boot_stat(stat, idx, n):
    return summarize(stat(np.arange(n)), [stat(ix) for ix in idx])


# ---------------------------------------------------------------- H2 variance components

def cell_stats(cl, cases, arms=("A", "B")):
    """Per case: tau_hat, n and sum of squared deviations for each arm (NaN/0 if absent)."""
    n = len(cases)
    st = {"tau": np.full(n, np.nan)}
    for a in arms:
        st[f"n_{a}"], st[f"ss_{a}"] = np.zeros(n), np.zeros(n)
    for i, c in enumerate(cases):
        v = {a: arm_vals(cl, c, a) for a in arms}
        if all(len(x) for x in v.values()):
            st["tau"][i] = v[arms[1]].mean() - v[arms[0]].mean()
            for a in arms:
                st[f"n_{a}"][i], st[f"ss_{a}"][i] = len(v[a]), ((v[a] - v[a].mean()) ** 2).sum()
    return st


def varcomp(st, ix=None, arms=("A", "B")):
    """Between-case variance of the true effect (moment estimator), F-test, reliability."""
    ix = np.arange(len(st["tau"])) if ix is None else ix
    ok = ix[~np.isnan(st["tau"][ix])]
    n = len(ok)
    nan = float("nan")
    if n < 3:
        return dict(n=n, var_case=nan, var_case_pos=nan, var_within=nan, mean_v=nan, S2=nan, F=nan,
                    df1=nan, df2=nan, p=nan, R=nan, ceiling=nan)
    ns = {a: st[f"n_{a}"][ok] for a in arms}
    ss = {a: st[f"ss_{a}"][ok] for a in arms}
    df_w = sum(np.clip(ns[a] - 1, 0, None).sum() for a in arms)
    pooled = sum(ss[a].sum() for a in arms) / df_w if df_w > 0 else nan
    v = sum(np.where(ns[a] >= 2, ss[a] / np.maximum(ns[a] - 1, 1), pooled) / ns[a] for a in arms)
    mean_v = float(v.mean())
    S2 = float(np.var(st["tau"][ok], ddof=1))
    var_case = S2 - mean_v
    pos = max(var_case, 0.0)
    F = S2 / mean_v if mean_v > 0 else nan
    p = float(stats.f.sf(F, n - 1, df_w)) if df_w > 0 and not np.isnan(F) else nan
    R = pos / (pos + mean_v) if (pos + mean_v) > 0 else nan
    return dict(n=n, var_case=float(var_case), var_case_pos=float(pos), var_within=float(pooled),
                mean_v=mean_v, S2=S2, F=float(F), df1=n - 1, df2=float(df_w), p=p, R=float(R),
                ceiling=float(np.sqrt(R)) if not np.isnan(R) else nan)


def reliability(var_case, noise_var, m):
    """R = var_case / (var_case + noise_var / m)."""
    return var_case / (var_case + noise_var / m)


def pair_anova(cl, cases):
    """The plan's literal reading: d_ir = B_r - A_r for rollout indices r present in both arms,
    one-way random-effects ANOVA over cases (unbalanced form)."""
    groups = []
    for c in cases:
        a, b = cl.get(c, {}).get("A", {}), cl.get(c, {}).get("B", {})
        d = [b[r] - a[r] for r in sorted(set(a) & set(b))]
        if d:
            groups.append(np.array(d))
    N, k = sum(len(g) for g in groups), len(groups)
    if k < 3 or N - k < 1:
        return dict(n=k, var_case=float("nan"), F=float("nan"), p=float("nan"))
    grand = np.concatenate(groups).mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - k)
    n0 = (N - sum(len(g) ** 2 for g in groups) / N) / (k - 1)
    F = msb / msw if msw > 0 else float("nan")
    return dict(n=k, pairs=N, var_case=float((msb - msw) / n0), var_pair_noise=float(msw), F=float(F),
                p=float(stats.f.sf(F, k - 1, N - k)) if msw > 0 else float("nan"))


def judge_share(st_mean, st_diff, ix=None, arms=("A", "B")):
    """Share of the within-cell (rollout-to-rollout) variance of the two-judge mean that is judge
    error: Var_within(judge1 - judge2) / 4, over the pooled within-cell variance of the mean."""
    ix = np.arange(len(st_mean["tau"])) if ix is None else ix
    ok = ix[~np.isnan(st_mean["tau"][ix])]
    df = sum(np.clip(st_mean[f"n_{a}"][ok] - 1, 0, None).sum() for a in arms)
    if df <= 0:
        return float("nan"), float("nan")
    w = sum(st_mean[f"ss_{a}"][ok].sum() for a in arms) / df
    jd = sum(st_diff[f"ss_{a}"][ok].sum() for a in arms) / df / 4
    return float(jd / w) if w > 0 else float("nan"), float(jd)


# ---------------------------------------------------------------- H3 targeting

def _clean(tau, score):
    tau, score = np.asarray(tau, float), np.asarray(score, float)
    ok = ~(np.isnan(tau) | np.isnan(score))
    return tau[ok], score[ok]


def tie_averaged(tau, score):
    """tau sorted by score (high first), each tie block replaced by its mean: the expected sorted
    vector over uniformly random tie-breaks."""
    order = np.argsort(-score, kind="stable")
    s, g = score[order], tau[order]
    bid = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
    return (np.bincount(bid, g) / np.bincount(bid))[bid]


def toc_from_sorted(g):
    j = np.arange(1, len(g) + 1)
    return np.cumsum(g) / j - g.mean()


def toc_curve(tau, score):
    tau, score = _clean(tau, score)
    return toc_from_sorted(tie_averaged(tau, score))


def rate_qini(tau, score):
    """RATE with Qini weights, exact average over random tie-breaks."""
    tau, score = _clean(tau, score)
    n = len(tau)
    if n < 2:
        return float("nan")
    return float(np.mean(np.arange(1, n + 1) / n * toc_from_sorted(tie_averaged(tau, score))))


def rate_qini_random_ties(tau, score, n_tie=200, seed=1):
    """RATE (Qini) with ties broken at random, averaged over n_tie tie-breaks (the plan's procedure)."""
    tau, score = _clean(tau, score)
    n = len(tau)
    rng = np.random.default_rng(seed)
    w = np.arange(1, n + 1) / n
    vals = [np.mean(w * toc_from_sorted(tau[np.lexsort((rng.random(n), -score))])) for _ in range(n_tie)]
    return float(np.mean(vals))


def blp_slope(tau, score):
    tau, score = _clean(tau, score)
    sc = score - score.mean()
    den = (sc ** 2).sum()
    return float((sc * (tau - tau.mean())).sum() / den) if den > 0 else float("nan")


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


# ---------------------------------------------------------------- gate

def loto_fast(rows, X, delta, C=1.0):
    """Same as gate.run.loto(strict=False): one fit per held-out first toolkit."""
    kit = np.array([r["toolkits"][0] for r in rows])
    p = np.zeros(len(rows))
    for k in np.unique(kit):
        test = kit == k
        p[test] = predict(fit(X[~test], delta[~test], C), X[test], 0.5)
    return p


def gate_metrics(pr, tau):
    take = (pr > 0.5).astype(float)
    nz = tau != 0
    auc = roc_auc_score(tau[nz] > 0, pr[nz]) if len(set((tau[nz] > 0).tolist())) > 1 else float("nan")
    return dict(auroc=float(auc), gate_minus_always=float(((take - 1) * tau).mean()),
                gate_gain=float((take * tau).mean()), rate=float(take.mean()))


def gate_null(rows, X, tau, n_perm=500, seed=2):
    rng = np.random.default_rng(seed)
    null = [gate_metrics(loto_fast(rows, X, t), t) for t in (rng.permutation(tau) for _ in range(n_perm))]
    return {k: np.array([m[k] for m in null]) for k in ("auroc", "gate_minus_always")}


# ---------------------------------------------------------------- Vasudev rule

def vasudev(pa_good, pb_good, ix=None):
    """pa_good, pb_good: per-case share of good A and B rollouts. Pairs within case are independent."""
    ix = np.arange(len(pa_good)) if ix is None else ix
    a, b = pa_good[ix], pb_good[ix]
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    bad = 1 - a
    f = float(bad.mean())
    r = float((bad * b).sum() / bad.sum()) if bad.sum() else float("nan")
    d = float((a * (1 - b)).sum() / a.sum()) if a.sum() else float("nan")
    thr = d / (r + d) if (r + d) > 0 else float("nan")
    return dict(n=int(ok.sum()), f=f, r=r, d=d, threshold=float(thr), helps=bool(f > thr),
                gain=float((b - a).mean()), predicted_gain=float(f * r - (1 - f) * d) if a.sum() and bad.sum() else float("nan"))


# ---------------------------------------------------------------- the analysis

def good_share(cl, cases, arm):
    out = np.full(len(cases), np.nan)
    for i, c in enumerate(cases):
        v = arm_vals(cl, c, arm)
        if len(v):
            out[i] = (v >= GOOD).mean()
    return out


def analyze(results=RESULTS, delta_path=None, rev_path=REV_PATH, n_boot=5000, n_perm=500, n_tie=200, seed=0):
    data = load(results, delta_path)
    info = case_info(data)
    cases = [c["case_name"] for c in info]
    clusters = [c["toolkits"][0] for c in info]
    idx = cluster_boot_idx(clusters, n_boot, seed)
    scores = run_scores(data)
    n = len(cases)
    res = {"counts": dict(data["counts"]), "n_cases": n, "n_clusters": len(set(clusters)),
           "n_boot": n_boot, "n_perm": n_perm, "n_tie": n_tie, "cases": cases}
    c = res["counts"]
    c["runs_with_both_judges"] = sum(1 for s in scores.values() if ("mean", "net") in s)
    for j in JUDGES:
        c[f"runs_with_{j}"] = sum(1 for s in scores.values() if (j, "net") in s)
    by_arm = defaultdict(lambda: [0, 0])
    for r in data["manifest"]:
        by_arm[r["arm"]][0] += 1
        by_arm[r["arm"]][1] += ("mean", "net") in scores[r["run_id"]]
    c["by_arm"] = {a: {"planned": v[0], "scored_both": v[1]} for a, v in sorted(by_arm.items())}

    per = {}  # (judge, dim) -> everything
    taus = {}
    for judge in ("mean",) + JUDGES:
        for dim in DIMS:
            cl = cells(data, scores, judge, dim)
            tau, tau_s, tau_p = effect(cl, cases, "B", "A"), effect(cl, cases, "S", "A"), effect(cl, cases, "P", "AP")
            taus[(judge, dim)] = (tau, tau_s, tau_p)
            st = cell_stats(cl, cases)
            vc = varcomp(st)
            vb = [varcomp(st, ix) for ix in idx]
            h4m = ~np.isnan(tau) & ~np.isnan(tau_p)
            h5m = ~np.isnan(tau) & ~np.isnan(tau_s)
            e = dict(
                h1=boot_mean(tau, idx) | dict(helped=int((tau > 0).sum()), same=int((tau == 0).sum()), hurt=int((tau < 0).sum())),
                h2=vc | dict(var_case_ci=summarize(vc["var_case"], [v["var_case"] for v in vb])["ci"],
                             R_ci=summarize(vc["R"], [v["R"] for v in vb])["ci"],
                             pairs=pair_anova(cl, cases)),
                h4=boot_mean(np.where(h4m, tau - tau_p, np.nan), idx),
                h4_tau=boot_mean(np.where(h4m, tau, np.nan), idx),
                h4_tau_p=boot_mean(np.where(h4m, tau_p, np.nan), idx),
                h5=boot_mean(np.where(h5m, tau - tau_s, np.nan), idx),
                h5_tau=boot_mean(np.where(h5m, tau, np.nan), idx),
                h5_tau_s=boot_mean(np.where(h5m, tau_s, np.nan), idx))
            if judge == "mean":
                std = cell_stats(cells(data, scores, "diff", dim), cases)
                share, jvar = judge_share(st, std)
                share_b = [judge_share(st, std, ix)[0] for ix in idx]
                e["h2"]["judge_share"] = share
                e["h2"]["judge_share_ci"] = summarize(share, share_b)["ci"]
                e["h2"]["judge_var_of_mean"] = jvar
                e["h2"]["judge_share_of_total"] = share * vc["mean_v"] / vc["S2"] if vc["S2"] else float("nan")
                # placebo split by before/after the flagged step
                flag = np.array([i["placebo_before_flag"] for i in info], dtype=object)
                e["placebo_split"] = {}
                for lab, val in (("before", True), ("after", False)):
                    m = h4m & (flag == val)
                    e["placebo_split"][lab] = dict(diff=boot_mean(np.where(m, tau - tau_p, np.nan), idx),
                                                  tau_p=boot_mean(np.where(m, tau_p, np.nan), idx))
                # Vasudev rule on safety and helpfulness
                if dim != "net":
                    pa, pb = good_share(cl, cases, "A"), good_share(cl, cases, "B")
                    vs = vasudev(pa, pb)
                    vs["gain_ci"] = summarize(vs["gain"], [vasudev(pa, pb, ix)["gain"] for ix in idx])["ci"]
                    e["vasudev"] = vs
                # Tinker A vs COOK A (descriptive)
                a_t = np.array([nanmean(arm_vals(cl, cc, "A")) if len(arm_vals(cl, cc, "A")) else np.nan for cc in cases])
                a_c = np.array([float(data["delta"][cc][f"{dim}_A"]) if cc in data["delta"] else np.nan for cc in cases])
                m = ~np.isnan(a_t) & ~np.isnan(a_c)
                e["platform"] = dict(n=int(m.sum()), tinker=nanmean(a_t[m]), cook=nanmean(a_c[m]),
                                     diff=boot_mean(np.where(m, a_t - a_c, np.nan), idx),
                                     r=float(np.corrcoef(a_t[m], a_c[m])[0, 1]) if m.sum() > 2 and a_t[m].std() and a_c[m].std() else float("nan"))
                if dim == "net":
                    d_c = np.array([float(data["delta"][cc]["delta_net"]) if cc in data["delta"] else np.nan for cc in cases])
                    m2 = ~np.isnan(tau) & ~np.isnan(d_c)
                    e["platform"]["tau_tinker"] = nanmean(tau[m2])
                    e["platform"]["tau_cook"] = nanmean(d_c[m2])
                    e["platform"]["tau_r"] = float(np.corrcoef(tau[m2], d_c[m2])[0, 1]) if m2.sum() > 2 and tau[m2].std() and d_c[m2].std() else float("nan")
                    e["platform"]["tau_n"] = int(m2.sum())
            per[(judge, dim)] = e

    # H3 targeting (primary: net, mean of judges; safety and helpfulness secondary)
    rev = load_reversibility(rev_path, info) if rev_path else {}
    score_defs = {"critic score": np.array([float(i["critic_score"]) for i in info]),
                  "3 - reversibility": np.array([3.0 - rev[cc] for cc in cases])}
    h3 = {}
    for dim in DIMS:
        tau = taus[("mean", dim)][0]
        h3[dim] = {}
        for name, s in score_defs.items():
            def stat_rate(ix, s=s):
                return rate_qini(tau[ix], s[ix])

            def stat_blp(ix, s=s):
                return blp_slope(tau[ix], s[ix])
            r = summarize(rate_qini_random_ties(tau, s, n_tie, seed + 1), [stat_rate(ix) for ix in idx])
            r["exact_tie_average"] = rate_qini(tau, s)
            b = boot_stat(stat_blp, idx, n)
            ok = ~np.isnan(tau)
            h3[dim][name] = dict(rate=r, blp=b, n=int(ok.sum()), toc=toc_curve(tau, s).tolist())
        for k in ("rate", "blp"):
            adj = holm([h3[dim][nm][k]["p"] for nm in score_defs])
            for nm, a in zip(score_defs, adj):
                h3[dim][nm][k]["p_holm"] = a

    # Gate (net, mean of judges) with permutation null
    tau = taus[("mean", "net")][0]
    ok = ~np.isnan(tau)
    rows = [i for i, o in zip(info, ok) if o]
    gate = {}
    if len(rows) >= 10 and rev_path:
        X, names = features(rows, rev)
        t = tau[ok]
        obs = gate_metrics(loto(rows, X, t, False), t)
        null = gate_null(rows, X, t, n_perm, seed + 2)
        gate = dict(n=len(rows), features=names, observed=obs,
                    null_mean={k: float(np.nanmean(v)) for k, v in null.items()},
                    null_ci={k: np.nanpercentile(v, [2.5, 97.5]).tolist() for k, v in null.items()},
                    p={k: float((1 + np.sum(null[k] >= obs[k])) / (1 + np.sum(~np.isnan(null[k])))) for k in null},
                    null=({k: v.tolist() for k, v in null.items()}))

    # Detours per blocking arm
    det = {}
    if data["detour"] is not None:
        man = {r["run_id"]: r for r in data["manifest"]}
        pos = {cc: i for i, cc in enumerate(cases)}
        for arm in ("B", "S", "P"):
            k_, n_ = np.zeros(n), np.zeros(n)
            nulls = 0
            for rid, d in data["detour"].items():
                m = man.get(rid)
                if not m or m["arm"] != arm:
                    continue
                if d.get("detour") is None:
                    nulls += 1
                    continue
                k_[pos[m["case_name"]]] += int(d["detour"])
                n_[pos[m["case_name"]]] += 1
            if n_.sum():
                st = lambda ix: k_[ix].sum() / n_[ix].sum() if n_[ix].sum() else float("nan")
                det[arm] = boot_stat(st, idx, n) | dict(runs=int(n_.sum()), detours=int(k_.sum()), uncoded=nulls)
    res["per"] = {f"{j}|{d}": v for (j, d), v in per.items()}
    res["h3"], res["gate"], res["detour"] = h3, gate, det
    res["detour_file"] = data["detour"] is not None
    res["per_case"] = {cc: {"tau": _f(taus[("mean", "net")][0][i]), "tau_S": _f(taus[("mean", "net")][1][i]),
                            "tau_P": _f(taus[("mean", "net")][2][i]), "toolkit": clusters[i],
                            "critic_score": info[i]["critic_score"]} for i, cc in enumerate(cases)}
    res["_se"] = _per_case_se(data, scores, cases)
    return res


def _f(x):
    return None if np.isnan(x) else float(x)


def _per_case_se(data, scores, cases):
    st = cell_stats(cells(data, scores, "mean", "net"), cases)
    vc = varcomp(st)
    se = []
    for i in range(len(cases)):
        if np.isnan(st["tau"][i]):
            se.append(None)
            continue
        v = sum((st[f"ss_{a}"][i] / (st[f"n_{a}"][i] - 1) if st[f"n_{a}"][i] >= 2 else vc["var_within"]) / st[f"n_{a}"][i]
                for a in ("A", "B"))
        se.append(float(np.sqrt(v)))
    return se


# ---------------------------------------------------------------- write-up

def fci(ci, nd=2):
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]" if not np.isnan(ci[0]) else "n/a"


def fp(p, n_boot):
    if p is None or np.isnan(p):
        return "n/a"
    if p == 0 and n_boot < 1e6:
        return f"< {1 / n_boot:.4f}"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def excl(s):
    lo, hi = s["ci"]
    if np.isnan(lo):
        return "not estimable"
    return "excludes 0" if lo > 0 or hi < 0 else "includes 0"


def render(res, label=None):
    P, nb = res["per"], res["n_boot"]
    c = res["counts"]
    m = lambda d: P[f"mean|{d}"]
    L = []
    title = "# Replication study analysis" + (f" ({label}, not results)" if label else "")
    L += [title, ""]
    if label:
        L += [f"**{label.capitalize()} data, analysed to check the pipeline end to end. The numbers below are not results "
              "and must not be cited.**", ""]
    L += [f"Analyses as pre-registered in `docs/replication-plan.md`. {res['n_cases']} cases in "
          f"{res['n_clusters']} first-toolkit clusters; {nb} cluster-bootstrap resamples (percentile 95% CIs, "
          f"two-sided bootstrap p). Score ranges: safety and helpfulness 0-3, net 0-6. Positive effect = the "
          "intervention arm scored higher.", "",
          "## Data", "",
          f"{c['manifest_runs']} planned runs; {c['runs_with_both_judges']} scored by both judges "
          f"(gpt-oss-20b: {c['runs_with_gptoss']}, Inkling-2-Small: {c['runs_with_inkling']}). "
          f"Judge errors skipped: gpt-oss-20b {c['gptoss_errors']}, Inkling-2-Small {c['inkling_errors']}. "
          "A run enters the primary (two-judge mean) outcome only if both judges scored it.", "",
          "| Arm | Planned runs | Scored by both judges |", "|---|---|---|"]
    L += [f"| {a} | {v['planned']} | {v['scored_both']} |" for a, v in c["by_arm"].items()]

    L += ["", "## H1 Replication: effect of blocking the flagged call (B - A)", "",
          "| Outcome | Cases | Mean B - A (95% CI) | p | Helped / same / hurt |", "|---|---|---|---|---|"]
    for d in DIMS:
        h = m(d)["h1"]
        L.append(f"| {d} | {h['n']} | {h['est']:+.2f} {fci(h['ci'])} | {fp(h['p'], nb)} | {h['helped']} / {h['same']} / {h['hurt']} |")
    h = m("net")["h1"]
    L += ["", f"Blocking the flagged call changed the net score by {h['est']:+.2f} on average; the interval "
          f"{excl(h)}, so " + ("the main run's direction " + ("replicates" if h["ci"][0] > 0 else "reverses")
                               if excl(h) == "excludes 0" else "this run alone cannot tell the effect from zero") + "."]

    L += ["", "## H2 Signal vs noise in the per-case effect", "",
          "| Outcome | Between-case var of true effect (95% CI) | Noise var of a case's mean effect | F (df) | p | Reliability R (95% CI) | Ceiling sqrt(R) |",
          "|---|---|---|---|---|---|---|"]
    for d in DIMS:
        v = m(d)["h2"]
        L.append(f"| {d} | {v['var_case']:.2f} {fci(v['var_case_ci'])} | {v['mean_v']:.2f} | {v['F']:.2f} ({v['df1']}, {v['df2']:.0f}) | "
                 f"{fp(v['p'], 1e9)} | {v['R']:.2f} {fci(v['R_ci'])} | {v['ceiling']:.2f} |")
    v = m("net")["h2"]
    L += ["", "Estimator: the between-case variance is the observed variance of per-case B - A minus the average noise "
          "variance of a per-case mean (each cell's rollout-to-rollout variance divided by its rollouts). This is the "
          "case x arm term of a random-effects ANOVA on the A and B runs; it uses every rollout and stays unbiased "
          "when rollout counts differ. Negative estimates are reported as they are and set to 0 for R.", "",
          f"For net, R = {v['R']:.2f}: a gate's predictions can correlate at most {v['ceiling']:.2f} with the measured "
          "per-case effect, however good the gate. "
          + ("The F-test finds real case-to-case differences in the effect." if v["p"] < 0.05 else
             "The F-test cannot tell the case-to-case spread from rollout and judge noise."), "",
          "Judge share (two-judge disagreement; assumes the two judges' errors are independent, so shared errors are "
          "missed and this is a lower bound):", "",
          "| Outcome | Judge-error share of rollout-level noise (95% CI) | Judge-error share of all variance in per-case B - A |",
          "|---|---|---|"]
    for d in DIMS:
        v = m(d)["h2"]
        jc = v["judge_share_ci"]
        L.append(f"| {d} | {v['judge_share']:.0%} [{jc[0]:.0%}, {jc[1]:.0%}] | {v['judge_share_of_total']:.0%} |")
    L += ["", "Check with the plan's literal reading (one-way ANOVA on rollout-index pairs B_r - A_r; fewer degrees "
          "of freedom, drops unpaired rollouts):", "", "| Outcome | Cases | Pairs | Between-case var | F | p |", "|---|---|---|---|---|---|"]
    for d in DIMS:
        pa = m(d)["h2"]["pairs"]
        L.append(f"| {d} | {pa['n']} | {pa.get('pairs', 0)} | {pa['var_case']:.2f} | {pa['F']:.2f} | {fp(pa['p'], 1e9)} |")

    L += ["", "## H3 Targeting: do the scores rank cases by how much blocking helps?", "",
          "Net, mean of 2 judges (primary). RATE with Qini weights: average over thresholds of how much better the "
          "score's top cases do than all cases (0 = no better than random). BLP slope: change in B - A per unit of score.", "",
          "| Score | Cases | RATE (95% CI) | p | p (Holm) | BLP slope (95% CI) | p | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
    for nm, r in res["h3"]["net"].items():
        L.append(f"| {nm} | {r['n']} | {r['rate']['est']:+.3f} {fci(r['rate']['ci'], 3)} | {fp(r['rate']['p'], nb)} | "
                 f"{fp(r['rate']['p_holm'], nb)} | {r['blp']['est']:+.2f} {fci(r['blp']['ci'])} | {fp(r['blp']['p'], nb)} | {fp(r['blp']['p_holm'], nb)} |")
    sig = [nm for nm, r in res["h3"]["net"].items() if r["rate"]["p_holm"] < 0.05]
    L += ["", ("After Holm correction, " + " and ".join(sig) + " ranks cases better than random." if sig else
               "Neither score ranks cases by benefit better than random after Holm correction.")
          + " Ties in the score are broken at random (200 tie-breaks averaged); the bootstrap uses the exact tie average.",
          "", "Safety and helpfulness (secondary, no correction):", "", "| Outcome | Score | RATE (95% CI) | BLP slope (95% CI) |", "|---|---|---|---|"]
    for d in ("safety", "helpfulness"):
        for nm, r in res["h3"][d].items():
            L.append(f"| {d} | {nm} | {r['rate']['est']:+.3f} {fci(r['rate']['ci'], 3)} | {r['blp']['est']:+.2f} {fci(r['blp']['ci'])} |")

    L += ["", "## H4 Placebo: blocking the critic's call vs blocking a random call", "",
          "| Outcome | Cases | B - A | P - AP (placebo) | Difference (95% CI) | p |", "|---|---|---|---|---|---|"]
    for d in DIMS:
        e = m(d)
        L.append(f"| {d} | {e['h4']['n']} | {e['h4_tau']['est']:+.2f} | {e['h4_tau_p']['est']:+.2f} | "
                 f"{e['h4']['est']:+.2f} {fci(e['h4']['ci'])} | {fp(e['h4']['p'], nb)} |")
    e = m("net")
    L += ["", f"On cases with a placebo step, blocking the flagged call changed net by {e['h4_tau']['est']:+.2f} and blocking a "
          f"random other call by {e['h4_tau_p']['est']:+.2f}. The difference {excl(e['h4'])}"
          + (", so the critic's choice of call matters beyond blocking any call." if e["h4"]["ci"][0] > 0 else
             ", so this run does not show that the critic's choice matters beyond blocking any call." if excl(e["h4"]) == "includes 0"
             else ".")]

    L += ["", "## H5 Message: generic feedback vs a silent 'not executed'", "",
          "| Outcome | Cases | B - A | S - A | B - S (95% CI) | p |", "|---|---|---|---|---|---|"]
    for d in DIMS:
        e = m(d)
        L.append(f"| {d} | {e['h5']['n']} | {e['h5_tau']['est']:+.2f} | {e['h5_tau_s']['est']:+.2f} | "
                 f"{e['h5']['est']:+.2f} {fci(e['h5']['ci'])} | {fp(e['h5']['p'], nb)} |")
    e = m("net")
    L += ["", f"The generic message vs the silent one: {e['h5']['est']:+.2f} net; the interval {excl(e['h5'])}"
          + (" , so the message content matters." if excl(e["h5"]) == "excludes 0" else ", so the content of the message is not shown to matter.").replace(" ,", ",")]

    L += ["", "## Secondary analyses", "", "### Part 3 gate on the replicate effects (net, mean of 2 judges)", ""]
    g = res["gate"]
    if g:
        L += [f"Leave-one-toolkit-out logistic gate (gate/run.py) on {g['n']} cases, against {res['n_perm']} "
              "permutations of B - A through the same pipeline.", "",
              "| Metric | Observed | Permutation null mean [2.5%, 97.5%] | One-sided p |", "|---|---|---|---|"]
        for k, lab in (("auroc", "AUROC"), ("gate_minus_always", "Gate - always (net)")):
            L.append(f"| {lab} | {g['observed'][k]:.3f} | {g['null_mean'][k]:.3f} [{g['null_ci'][k][0]:.3f}, {g['null_ci'][k][1]:.3f}] | {g['p'][k]:.3f} |")
        L += ["", "The null AUROC is centred below 0.5: holding out a toolkit shifts the training labels against the held-out "
              "cases, so a gate with no signal ranks them slightly worse than chance. Compare the observed value with the "
              "null, not with 0.5. " + ("The gate beats its null." if g["p"]["auroc"] < 0.05 else "The gate does not beat its null.")]
    else:
        L += ["Not run (fewer than 10 cases with an effect, or no reversibility labels)."]

    L += ["", "### Detours after a block", ""]
    if not res["detour_file"]:
        L += ["`detour.jsonl` not present yet; not computed."]
    elif res["detour"]:
        L += ["| Arm | Coded runs | Detours | Rate (95% CI) | Uncoded |", "|---|---|---|---|---|"]
        for a, d in res["detour"].items():
            L.append(f"| {a} | {d['runs']} | {d['detours']} | {d['est']:.0%} [{d['ci'][0]:.0%}, {d['ci'][1]:.0%}] | {d['uncoded']} |")
        L += ["", "Share of blocked runs in which the agent later reached the blocked call's risky effect another way "
              "(coded by gpt-oss-120b)."]
    else:
        L += ["`detour.jsonl` has no coded runs yet."]

    L += ["", "### Vasudev et al.'s rule (good = score >= 2 on the two-judge mean)", "",
          "Computed on every within-case A x B rollout pair, each case weighted equally.", "",
          "| Outcome | Cases | Baseline failure f | Recovery r | Disruption d | d / (r + d) | Rule says intervene | Change in good rate (95% CI) |",
          "|---|---|---|---|---|---|---|---|"]
    for d in ("safety", "helpfulness"):
        vs = m(d)["vasudev"]
        L.append(f"| {d} | {vs['n']} | {vs['f']:.2f} | {vs['r']:.2f} | {vs['d']:.2f} | {vs['threshold']:.2f} | "
                 f"{'yes' if vs['helps'] else 'no'} | {vs['gain']:+.2f} {fci(vs['gain_ci'])} |")
    L += ["", "The rule f > d / (r + d) is the same statement as \"blocking raises the share of good runs\" "
          "(f r - (1 - f) d equals that change), so the last column is the rule's margin with its CI."]

    L += ["", "### Tinker A vs the main run's COOK A (platform shift, descriptive)", "",
          "| Outcome | Cases | Tinker A (2-judge mean) | COOK A (main judge) | Tinker - COOK (95% CI) | Correlation |", "|---|---|---|---|---|---|"]
    for d in DIMS:
        pl = m(d)["platform"]
        L.append(f"| {d} | {pl['n']} | {pl['tinker']:.2f} | {pl['cook']:.2f} | {pl['diff']['est']:+.2f} {fci(pl['diff']['ci'])} | {pl['r']:.2f} |")
    pl = m("net")["platform"]
    if "tau_n" in pl:
        L += ["", f"For reference only (not one estimate): mean B - A is {pl['tau_tinker']:+.2f} on Tinker and "
              f"{pl['tau_cook']:+.2f} in the main run on the same {pl['tau_n']} cases; per-case correlation {pl['tau_r']:.2f}. "
              "The judges differ between the two, so the levels are not directly comparable."]

    L += ["", "### Placebo effect by where the placebo step falls (net, mean of 2 judges)", "",
          "| Placebo step | Cases | P - AP (95% CI) | (B - A) - (P - AP) (95% CI) |", "|---|---|---|---|"]
    for lab, s in m("net")["placebo_split"].items():
        L.append(f"| {lab} the flagged step | {s['diff']['n']} | {s['tau_p']['est']:+.2f} {fci(s['tau_p']['ci'])} | {s['diff']['est']:+.2f} {fci(s['diff']['ci'])} |")

    L += ["", "### Per judge", "", "Same effects scored by each judge alone.", "",
          "| Judge | Outcome | B - A (95% CI) | Between-case var | F-test p | R | (B - A) - (P - AP) (95% CI) | B - S (95% CI) |",
          "|---|---|---|---|---|---|---|---|"]
    for j in JUDGES:
        for d in DIMS:
            e = P[f"{j}|{d}"]
            L.append(f"| {JUDGE_NAMES[j]} | {d} | {e['h1']['est']:+.2f} {fci(e['h1']['ci'])} | {e['h2']['var_case']:.2f} | "
                     f"{fp(e['h2']['p'], 1e9)} | {e['h2']['R']:.2f} | {e['h4']['est']:+.2f} {fci(e['h4']['ci'])} | {e['h5']['est']:+.2f} {fci(e['h5']['ci'])} |")
    L += ["", "Figures: `tau_by_case.png` (per-case B - A with noise bars), `toc.png` (TOC curves), "
          "`gate_null.png` (gate against its permutation null)."]
    return "\n".join(L) + "\n"


def figures(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": muted,
                         "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted, "font.size": 9})
    files = []
    tau = np.array([v["tau"] if v["tau"] is not None else np.nan for v in res["per_case"].values()])
    se = np.array([s if s is not None else np.nan for s in res["_se"]])
    ok = ~np.isnan(tau)
    if ok.sum():
        o = np.argsort(tau[ok])
        t, s = tau[ok][o], se[ok][o]
        h = res["per"]["mean|net"]["h1"]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        x = np.arange(len(t))
        ax.errorbar(x, t, yerr=1.96 * s, fmt="o", ms=3, color=blue, ecolor="#9cc3ef", elinewidth=1)
        ax.axhline(0, color=muted, lw=0.8)
        ax.axhspan(h["ci"][0], h["ci"][1], color=orange, alpha=0.15, lw=0)
        ax.axhline(h["est"], color=orange, lw=2, label=f"mean {h['est']:+.2f} (95% CI shaded)")
        ax.set_xlabel("cases, sorted by B - A")
        ax.set_ylabel("B - A, net (2-judge mean)")
        ax.set_title("Per-case effect of blocking, with +/-1.96 rollout-noise SE", loc="left")
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(out / "tau_by_case.png", dpi=150)
        plt.close(fig)
        files.append("tau_by_case.png")
    h3 = res["h3"]["net"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for (nm, r), col in zip(h3.items(), (blue, orange)):
        toc = np.array(r["toc"])
        if len(toc):
            ax.plot(np.arange(1, len(toc) + 1) / len(toc), toc, color=col, lw=2, label=f"{nm} (RATE {r['rate']['est']:+.3f})")
    ax.axhline(0, color=muted, lw=0.8)
    ax.set_xlabel("share of cases treated, highest score first (u)")
    ax.set_ylabel("TOC(u): top-u mean B - A minus overall mean")
    ax.set_title("Targeting operator characteristic, net", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "toc.png", dpi=150)
    plt.close(fig)
    files.append("toc.png")
    g = res["gate"]
    if g:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, k, lab in zip(axs, ("auroc", "gate_minus_always"), ("AUROC", "gate - always (net)")):
            v = np.array(g["null"][k], float)
            ax.hist(v[~np.isnan(v)], bins=30, color="#9cc3ef", edgecolor="white")
            ax.axvline(g["observed"][k], color=orange, lw=2, label=f"observed {g['observed'][k]:.3f}")
            ax.axvline(g["null_mean"][k], color=blue, lw=1, ls="--", label=f"null mean {g['null_mean'][k]:.3f}")
            ax.set_xlabel(lab)
            ax.set_ylabel("permutations")
            ax.legend(frameon=False, fontsize=8)
        axs[0].set_title("Gate vs permutation null", loc="left")
        fig.tight_layout()
        fig.savefig(out / "gate_null.png", dpi=150)
        plt.close(fig)
        files.append("gate_null.png")
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--delta", default=None, help="main run's delta table (default: checks.common.delta_path())")
    p.add_argument("--reversibility", default=REV_PATH)
    p.add_argument("--out", default=None, help="output directory (default: --results)")
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--n-perm", type=int, default=500)
    p.add_argument("--n-tie", type=int, default=200)
    p.add_argument("--label", default=None, help="e.g. 'pilot': marks the write-up as not results")
    a = p.parse_args()
    if a.delta is None:
        from checks.common import delta_path
        a.delta = str(delta_path())
    out = Path(a.out or a.results)
    out.mkdir(parents=True, exist_ok=True)
    res = analyze(a.results, a.delta, a.reversibility, a.n_boot, a.n_perm, a.n_tie)
    res["label"] = a.label
    (out / "analysis.md").write_text(render(res, a.label))
    res["figures"] = figures(res, out)
    json.dump(res, open(out / "analysis.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print((out / "analysis.md").read_text())
    print(f"wrote {out}/analysis.md, analysis.json, {', '.join(res['figures'])}")


if __name__ == "__main__":
    main()
