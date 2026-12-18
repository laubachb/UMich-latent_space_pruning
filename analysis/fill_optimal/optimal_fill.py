#!/usr/bin/env python3
"""Training subset that minimizes the frame mean fill distance (discrete k-median), per element.

Space: frame-averaged SOAP vectors, z-scored (the space of ffill_soap_mean in
analysis/exploratory_predictors/frame_fill.py). For subset size k = n_select(N, p):

    minimize  (1/N) sum_i min_{j in S} ||z_i - z_j||   over |S| = k

Solved exactly as an integer program (y_j = frame j selected, x_ij = frame i assigned to j):
    min sum_ij d_ij x_ij   s.t.  sum_j x_ij = 1,  x_ij <= y_j,  sum_j y_j = k,  x, y in {0, 1}
with HiGHS (scipy.optimize.milp), and cross-checked with a greedy build + best-improvement swap search (PAM).

Writes, per element, <out>/<El>_fillopt-soap_mean_<p>percent_replicate01.json (frames, same format as
lsp.selection.export_cuts) with a matching *_info.json, and a summary CSV comparing the optimum with the
fitted subsets of the three samplers and random selection at the same retention.

    python analysis/fill_optimal/optimal_fill.py <out dir> [percent]
    python analysis/fill_optimal/optimal_fill.py --curve <out.csv>     # optimum at 1-75 % retention, all elements
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from lsp import data, descriptors, paths, selection

ELEMENTS = ["Ni", "Cu", "Li", "Mo", "Si", "Ge"]
HERE = Path(__file__).resolve().parent
PER_CUT = HERE.parent / "exploratory_predictors" / "out" / "frame_fill_per_cut.csv"


def distances(el, space="soap_mean"):
    X = np.load(paths.results_dir(el, "descriptors") / f"{space}.npy")
    Z = descriptors.standardize(X)
    sq = (Z * Z).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * Z @ Z.T, 0.0))


def fill(D, S):
    return D[:, S].min(axis=1).mean()


def solve_ilp(D, k):
    n = len(D)
    nx = n * n                                   # x_ij, row-major, then y_j
    c = np.concatenate([D.ravel(), np.zeros(n)])
    rows_assign = sparse.hstack([sparse.kron(sparse.eye(n), np.ones((1, n))), sparse.csr_matrix((n, n))])
    link = sparse.hstack([sparse.eye(nx), -sparse.kron(np.ones((n, 1)), sparse.eye(n))])     # x_ij - y_j <= 0
    card = sparse.hstack([sparse.csr_matrix((1, nx)), sparse.csr_matrix(np.ones((1, n)))])
    cons = [LinearConstraint(rows_assign, 1, 1), LinearConstraint(link, -np.inf, 0), LinearConstraint(card, k, k)]
    res = milp(c, constraints=cons, integrality=np.ones(nx + n), bounds=Bounds(0, 1),
               options={"time_limit": 1800, "mip_rel_gap": 0.0})
    if res.x is None:
        raise RuntimeError(res.message)
    S = np.sort(np.where(res.x[nx:] > 0.5)[0])
    return S, res


def solve_swap(D, k, starts=20, seed=0):
    """Greedy build, then best-improvement swaps until no swap lowers the objective; best of several starts."""
    rng = np.random.default_rng(seed)
    n = len(D)
    best = None
    for s in range(starts):
        if s == 0:                                # deterministic greedy build
            S = [int(np.argmin(D.sum(0)))]
            while len(S) < k:
                cur = D[:, S].min(1)
                gain = np.maximum(cur[:, None] - D, 0).sum(0)
                gain[S] = -1
                S.append(int(np.argmax(gain)))
        else:
            S = list(rng.choice(n, k, replace=False))
        while True:
            base = fill(D, S)
            bestswap = (0.0, None, None)
            for a in range(k):
                rest = S[:a] + S[a + 1:]
                m = D[:, rest].min(1)
                cand = np.minimum(m[:, None], D).mean(0)          # objective with S[a] replaced by each j
                cand[S] = np.inf
                j = int(np.argmin(cand))
                if base - cand[j] > bestswap[0] + 1e-12:
                    bestswap = (base - cand[j], a, j)
            if bestswap[1] is None:
                break
            S[bestswap[1]] = bestswap[2]
        S = np.sort(S)
        if best is None or fill(D, S) < fill(D, best) - 1e-12:
            best = S
    return best


def main(out, p=5):
    out.mkdir(parents=True, exist_ok=True)
    from monty.serialization import dumpfn
    ref = pd.read_csv(PER_CUT)
    rows = []
    for el in ELEMENTS:
        frames = data.load_frames(el)
        names, cat = data.categories(frames)
        D = distances(el)
        n = len(D)
        k = selection.n_select(n, p)
        t0 = time.time()
        S, res = solve_ilp(D, k)
        t_ilp = time.time() - t0
        S2 = solve_swap(D, k)
        f_opt, f_swap = fill(D, S), fill(D, S2)
        r = ref[(ref.element == el) & (ref.percent == p) & (ref.replicate <= 10)]
        r = r.assign(sampler=r.method.str.split("-").str[0])
        med = r.groupby("sampler").ffill_soap_mean.median()
        best_fit = r.ffill_soap_mean.min()
        comp = pd.Series([names[c] for c in cat[S]]).value_counts().to_dict()
        rows.append(dict(element=el, n_frames=n, k=k, fill_opt=f_opt, fill_swap=f_swap, ilp_status=res.message,
                         ilp_seconds=round(t_ilp, 1), fill_kmedoids_median=med.get("kmedoids"),
                         fill_fps_median=med.get("fps"), fill_leverage_median=med.get("leverage"),
                         fill_random_median=med.get("random"), fill_best_fitted_subset=best_fit,
                         n_atoms=int(sum(frames[i]["num_atoms"] for i in S)), indices=" ".join(map(str, S)),
                         composition=json.dumps(comp)))
        stem = f"{el}_fillopt-soap_mean_{p}percent_replicate01"
        dumpfn([frames[i] for i in S], out / f"{stem}.json", indent=None)
        with open(out / f"{stem}_info.json", "w") as fh:
            json.dump(dict(method="fillopt-soap_mean", dataset=el, percent=p, replicate=1, seed=None, n_original=n,
                           n_selected=int(k), selected_indices=S.tolist(), objective="frame mean fill distance",
                           space="soap_mean (z-scored)", fill=f_opt, solver="HiGHS MILP, optimal"), fh)
        print(f"[{el}] k={k} opt={f_opt:.3f} swap={f_swap:.3f} kmed={med.get('kmedoids'):.3f} "
              f"random={med.get('random'):.3f} ({t_ilp:.0f} s, {res.message})", flush=True)
    pd.DataFrame(rows).to_csv(out / f"summary_{p}percent.csv", index=False)


def curve(out, percents=(1, 2, 5, 10, 25, 50, 75)):
    """Optimal frame mean fill distance at every retention (indices only, no frame export)."""
    rows = []
    for el in ELEMENTS:
        D = distances(el)
        for p in percents:
            k = selection.n_select(len(D), p)
            t0 = time.time()
            S, res = solve_ilp(D, k)
            rows.append(dict(element=el, percent=p, k=k, fill_opt=fill(D, S), status=res.message,
                             seconds=round(time.time() - t0, 1), indices=" ".join(map(str, S))))
            print(f"[{el}] {p}% k={k} opt={rows[-1]['fill_opt']:.3f} ({rows[-1]['seconds']} s)", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    if sys.argv[1] == "--curve":          # python optimal_fill.py --curve <out.csv>
        curve(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]), *(int(a) for a in sys.argv[2:3]))
