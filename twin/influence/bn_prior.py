"""a(b) under a Bayesian-network prior fitted to the binned cohort.

Model: tree-augmented naive Bayes (TAN) over the 13 free entries, conditional on the secret s.
    Pr[x | s] = prod_j Pr[x_j | s, x_pa(j)],
the feature tree is the maximum spanning tree of the weighted conditional mutual information I(X_i; X_j | s),
and every conditional table is smoothed with a Dirichlet pseudo-count alpha per cell (counts in
effective-sample units: survey weights rescaled to sum to n). Naive Bayes (no feature edges) is the
special case used as a reference.

Only the free entries are modelled. The forced entries (DIQ010, HbA1c, FPG) are always in H, and
a_dagger(L) depends only on the marginal Pr[x_L | s] over L subset of the free entries, so their
distribution never enters (their structural zeros make a(b) = inf for b < 3, as before).

a_dagger(L) = max over bin-cells v of L of |log Pr[v | s] - log Pr[v | not s]|, computed exactly:
sum-product elimination of the H entries (same order for both classes, so the resulting factors align),
then max-sum elimination of the L entries on the log-ratio factors. No enumeration of the joint cells.
"""

import argparse
import itertools
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from twin.data.bins import encode_cohort, fit_bins, load_config
from twin.influence.curve import FORCED_H, ab_curve, plot_curves

Factor = Tuple[Tuple[str, ...], np.ndarray]


# ----------------------------------------------------------------------------- structure + parameters
def cond_mutual_info(xi, xj, s, w, ki, kj) -> float:
    """Weighted I(X_i; X_j | S) from the empirical distribution."""
    tot = 0.0
    for c in (0, 1):
        m = s == c
        pc = w[m].sum() / w.sum()
        joint = np.zeros((ki, kj))
        np.add.at(joint, (xi[m], xj[m]), w[m])
        joint /= joint.sum()
        pi, pj = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
        nz = joint > 0
        tot += pc * float((joint[nz] * np.log(joint[nz] / (pi @ pj)[nz])).sum())
    return tot


def tan_tree(X: pd.DataFrame, s, w, n_bins: Dict[str, int], root: str) -> Dict[str, str]:
    """Maximum spanning tree on conditional MI (Prim), directed away from root. Returns child -> parent."""
    names = list(X.columns)
    cmi = {}
    for a, b in itertools.combinations(names, 2):
        cmi[a, b] = cmi[b, a] = cond_mutual_info(X[a].to_numpy(), X[b].to_numpy(), s, w, n_bins[a], n_bins[b])
    parent, in_tree = {}, {root}
    while len(in_tree) < len(names):
        a, b = max(((a, b) for a in in_tree for b in names if b not in in_tree), key=lambda e: cmi[e])
        parent[b] = a
        in_tree.add(b)
    return parent


def fit_cpts(X: pd.DataFrame, s, w, n_bins, parent: Dict[str, str], alpha: float) -> Dict[int, List[Factor]]:
    """Per class c: one factor per entry j, Pr[x_j | s=c, x_pa(j)], as ((j, pa), table[x_j, x_pa])."""
    w_eff = w * len(w) / w.sum()
    out = {0: [], 1: []}
    for j in X.columns:
        xj = X[j].to_numpy()
        pa = parent.get(j)
        for c in (0, 1):
            m = s == c
            if pa is None:
                cnt = np.bincount(xj[m], weights=w_eff[m], minlength=n_bins[j]) + alpha
                out[c].append(((j,), cnt / cnt.sum()))
            else:
                cnt = np.zeros((n_bins[j], n_bins[pa]))
                np.add.at(cnt, (xj[m], X[pa].to_numpy()[m]), w_eff[m])
                cnt += alpha
                out[c].append(((j, pa), cnt / cnt.sum(axis=0, keepdims=True)))
    return out


def log_lik(X: pd.DataFrame, s, cpts, parent) -> np.ndarray:
    """log Pr[x_i | s_i] per row."""
    ll = np.zeros(len(X))
    for c in (0, 1):
        m = s == c
        for scope, t in cpts[c]:
            idx = tuple(X[v].to_numpy()[m] for v in scope)
            ll[m] += np.log(t[idx])
    return ll


# ----------------------------------------------------------------------------- factor elimination
_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _sum_out(factors: List[Factor], v: str) -> List[Factor]:
    touch = [f for f in factors if v in f[0]]
    rest = [f for f in factors if v not in f[0]]
    scope = sorted({u for f in touch for u in f[0]})
    out_scope = [u for u in scope if u != v]
    sym = {u: _LETTERS[i] for i, u in enumerate(scope)}
    expr = ",".join("".join(sym[u] for u in f[0]) for f in touch) + "->" + "".join(sym[u] for u in out_scope)
    return rest + [(tuple(out_scope), np.einsum(expr, *[f[1] for f in touch]))]


def _max_out(factors: List[Factor], v: str) -> List[Factor]:
    """Max-sum: factors hold additive log terms."""
    touch = [f for f in factors if v in f[0]]
    rest = [f for f in factors if v not in f[0]]
    scope = sorted({u for f in touch for u in f[0]})
    total = np.zeros([1] * len(scope))
    for sc, t in touch:
        shape = [t.shape[sc.index(u)] if u in sc else 1 for u in scope]
        perm = [sc.index(u) for u in scope if u in sc]
        total = total + np.transpose(t, perm).reshape(shape)
    out_scope = [u for u in scope if u != v]
    return rest + [(tuple(out_scope), total.max(axis=scope.index(v)))]


def _order(factors: List[Factor], targets: Sequence[str]) -> List[str]:
    """Greedy min-scope elimination order (deterministic)."""
    scopes = [set(f[0]) for f in factors]
    left, order = set(targets), []
    while left:
        best = min(sorted(left), key=lambda v: len(set().union(*[sc for sc in scopes if v in sc])))
        merged = set().union(*[sc for sc in scopes if best in sc]) - {best}
        scopes = [sc for sc in scopes if best not in sc] + [merged]
        left.remove(best)
        order.append(best)
    return order


def a_dagger_bn(cpts: Dict[int, List[Factor]], L: Sequence[str], H_free: Sequence[str]) -> float:
    if not L:
        return 0.0
    order = _order(cpts[1], H_free)
    marg = {}
    for c in (0, 1):
        fs = list(cpts[c])
        for v in order:
            fs = _sum_out(fs, v)
        marg[c] = fs
    assert [f[0] for f in marg[0]] == [f[0] for f in marg[1]]
    g = [(sc, np.log(t1) - np.log(t0)) for (sc, t1), (_, t0) in zip(marg[1], marg[0])]
    best = 0.0
    for sign in (1.0, -1.0):
        fs = [(sc, sign * t) for sc, t in g]
        for v in _order(fs, L):
            fs = _max_out(fs, v)
        best = max(best, float(sum(np.asarray(t).sum() for _, t in fs)))
    return best


def enumerate_bn(cpts, free: Sequence[str], forced: Sequence[str] = FORCED_H) -> pd.DataFrame:
    rows = []
    for mask in range(1 << len(free)):
        H_free = [free[i] for i in range(len(free)) if mask >> i & 1]
        L = [c for c in free if c not in H_free]
        rows.append({"b": len(forced) + len(H_free), "size_L": len(L), "H": "|".join(list(forced) + H_free),
                     "L": "|".join(L), "a": a_dagger_bn(cpts, L, H_free)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/processed/cohort.parquet")
    ap.add_argument("--config", default="configs/bins_fine.yaml")
    ap.add_argument("--out", default="results/bn")
    ap.add_argument("--root", default="age")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 1.0, 10.0])
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cohort = pd.read_parquet(args.cohort)
    bins = fit_bins(cohort, load_config(args.config))
    codes = encode_cohort(cohort, bins)
    free = [c for c in codes.columns if c not in FORCED_H]
    X = codes[free]
    n_bins = {k: bins[k].n_bins for k in free}
    w = cohort["weight_svy"].to_numpy(float)
    s = cohort["s"].to_numpy().astype(int)
    n_entries = codes.shape[1]

    parent = tan_tree(X, s, w, n_bins, args.root)
    models = {f"TAN, α = {a:g}": (parent, a) for a in args.alphas}
    models["naive Bayes, α = 1"] = ({}, 1.0)

    # held-out fit: mean weighted log Pr[x | s] per person, k-fold (structure refit per fold)
    rng = np.random.default_rng(0)
    fold = rng.integers(0, args.folds, len(X))
    cv = {}
    for name, (par, a) in models.items():
        lls = np.zeros(len(X))
        for k in range(args.folds):
            tr, te = fold != k, fold == k
            par_k = tan_tree(X[tr], s[tr], w[tr], n_bins, args.root) if par else {}
            cp = fit_cpts(X[tr], s[tr], w[tr], n_bins, par_k, a)
            lls[te] = log_lik(X[te].reset_index(drop=True), s[te], cp, par_k)
        cv[name] = float(np.average(lls, weights=w))

    curves, alls = {}, {}
    for name, (par, a) in models.items():
        cpts = fit_cpts(X, s, w, n_bins, par, a)
        df = enumerate_bn(cpts, free)
        alls[name] = df
        curves[name] = ab_curve(df, n_entries)

    wide = pd.DataFrame({"b": curves[next(iter(curves))]["b"]})
    for name, c in curves.items():
        wide[name] = c["a"].to_numpy()
        wide[name + " | L"] = c["L"].to_numpy()
    wide.to_csv(os.path.join(args.out, "ab_curves.csv"), index=False)
    pd.concat([d.assign(model=k) for k, d in alls.items()]).to_csv(os.path.join(args.out, "a_dagger_all.csv"), index=False)

    budgets = []
    for name, c in curves.items():
        for B in (0.5, 1, 2, 4, 8):
            best, bstar = max((((B - a) / b, int(b)) for b, a in zip(c["b"], c["a"]) if np.isfinite(a) and a < B),
                              default=(np.nan, None))
            budgets.append({"model": name, "B": B, "eps_T": best, "b_star": bstar, "gain_vs_groupDP": best / (B / n_entries)})
    pd.DataFrame(budgets).to_csv(os.path.join(args.out, "budgets.csv"), index=False)

    plot_curves({"TAN, \u03b1 = 1": curves["TAN, \u03b1 = 1"]}, os.path.join(args.out, "ab_bn.pdf"))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"tree_parent": parent, "root": args.root, "cv_mean_loglik": cv},
                  f, indent=2)
    print("tree:", parent)
    print("CV mean log-lik:", {k: round(v, 3) for k, v in cv.items()})
    print(wide[["b"] + list(curves)].round(3).to_string(index=False))
    print(pd.DataFrame(budgets).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
