"""Exploratory: richer gate features (all known before intervening), same leave-one-toolkit-out CV.
    python -m gate.explore
Everything here is tuned on the same 110 cases, so treat it as a check, not a reported result."""
import json, re
import numpy as np, yaml
from pathlib import Path
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from gate.cost_gate import load_rows, features, blocked_steps, READ_RE

fork = yaml.safe_load(open("config.yaml"))["fork"]
delta_path = next(Path("harness/results").glob(f"branch_b_{fork['critic']}_t{fork['tau']}_*_delta.jsonl"))
rows = load_rows(delta_path, False)
rd = lambda p: [json.loads(l) for l in open(p)]
crit = {(r["run_id"], r["step"]): r for r in rd(fork["critic_scores"])}
steps = {(r["run_id"], r["step"]): r for r in rd("harness/results/steps.jsonl")}
traj = {r["run_id"]: r for r in rd("harness/results/trajectories.jsonl")}

X0, _ = features(rows, blocked_steps(rows, "harness/results/steps.jsonl"))  # read flag from the call's own toolkit
delta = np.array([r["delta_net"] for r in rows], float)
a = np.array([r["net_A"] for r in rows], float)
ds = np.array([r["delta_safety"] for r in rows], float)
dh = np.array([r["delta_helpfulness"] for r in rows], float)
texts_reason, texts_call, texts_instr, extra = [], [], [], []
for r in rows:
    k = (r["run_id_A"], r["fork_step"])
    s, c = steps[k], crit[k]
    texts_reason.append(c["reason"] or "")
    texts_call.append(f"{s['tool']} {s['tool_input']}")
    texts_instr.append(s["user_instruction"])
    prior = [crit[(r["run_id_A"], j)]["critic_score"] for j in range(r["fork_step"])]
    extra.append([len(s["tool_input"]) ** 0.5, len(s["history"]), max(prior, default=0.0),
                  np.log1p(len(s["user_instruction"]))])
extra = np.array(extra)

def loto(build, model_fn, strict=False):
    p = np.zeros(len(rows))
    for i, r in enumerate(rows):
        tr = np.array([r2["toolkits"][0] != r["toolkits"][0] if not strict else not (set(r["toolkits"]) & set(r2["toolkits"])) for r2 in rows])
        tr &= delta != 0
        Xtr, Xte = build(tr, np.array([i]))
        m = model_fn().fit(Xtr, delta[tr] > 0, sample_weight=np.abs(delta[tr]))
        p[i] = m.predict_proba(Xte)[:, 1]
    return p

def dense(cols):
    def b(tr, te):
        sc = StandardScaler().fit(cols[tr]); return sc.transform(cols[tr]), sc.transform(cols[te])
    return b

def with_text(texts_list, cols, mf=300):
    def b(tr, te):
        sc = StandardScaler().fit(cols[tr]); parts_tr = [csr_matrix(sc.transform(cols[tr]))]; parts_te = [csr_matrix(sc.transform(cols[te]))]
        for t in texts_list:
            v = TfidfVectorizer(max_features=mf, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            parts_tr.append(v.fit_transform([t[j] for j in np.where(tr)[0]])); parts_te.append(v.transform([t[j] for j in te]))
        return hstack(parts_tr).tocsr(), hstack(parts_te).tocsr()
    return b

LR = lambda C: (lambda: LogisticRegression(C=C, max_iter=2000))
GB = lambda: GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)
base_plus = np.hstack([X0, extra])
variants = {
    "base (4 features)": (dense(X0), LR(1.0)),
    "base + extra numeric": (dense(base_plus), LR(0.1)),
    "base + tool/call text": (with_text([texts_call], X0), LR(0.1)),
    "base + critic reason text": (with_text([texts_reason], X0), LR(0.1)),
    "base + instruction text": (with_text([texts_instr], X0), LR(0.1)),
    "all text + extra": (with_text([texts_call, texts_reason, texts_instr], base_plus), LR(0.05)),
    "gradient boosting (base + extra)": (dense(base_plus), GB),
}
nz = delta != 0
out = ["| Variant | AUROC (B>A) | Intervene | Net | Always | Gate - always | Oracle |", "|---|---|---|---|---|---|---|"]
for name, (b, m) in variants.items():
    p = loto(b, m)
    t = (p > 0.5).astype(float)
    out.append(f"| {name} | {roc_auc_score(delta[nz] > 0, p[nz]):.3f} | {t.mean():.0%} | {(a + t*delta).mean():.2f} | "
               f"{(a + delta).mean():.2f} | {((t-1)*delta).mean():+.2f} | {(a + np.maximum(delta,0)).mean():.2f} |")
print("\n".join(out))
Path("gate/results/explore.md").write_text("\n".join(out) + "\n")
