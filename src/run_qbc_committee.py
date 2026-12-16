#!/usr/bin/env python3
"""Bootstrap committee of force-only ridge fits for query-by-committee cluster selection (compute-node job).

    python run_qbc_committee.py --amat GEN_FF/A_comb.txt --labels GEN_FF/b-labeled_comb.txt \
        --b GEN_FF/b_comb.txt [--weights GEN_FF/weights_comb.dat] --k 8 --ridge 1e-6 --outdir QBC_COMMITTEE

Keeps only force rows (labels other than '+1', 'G_+1', 's_*', 'G_s_*'), drops exact-zero columns (energy
offsets) so the width matches FITENER=false candidate descriptors, then solves K weighted ridge problems
on row-bootstrap resamples: (A_s^T A_s + lam I) x = A_s^T b_s with lam = ridge * trace(A^T A)/n_feat.
Writes committee.npy (n_kept x K), committee_mean.npy, kept_columns.txt, sigma_ref.txt (force RMSE of the
mean model on all training force rows) and qbc_committee.log.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np


def say(log, msg):
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--amat", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--ridge", type=float, default=1.0e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    log = open(os.path.join(a.outdir, "qbc_committee.log"), "w")
    t0 = time.time()

    labels = [ln.split()[0] if ln.split() else "" for ln in open(a.labels)]
    b = np.loadtxt(a.b)
    w = np.loadtxt(a.weights) if a.weights and os.path.isfile(a.weights) else np.ones(len(b))
    force = np.array([not (s in ("+1", "G_+1") or s.startswith("s_") or s.startswith("G_s_")) for s in labels])
    n_force = int(force.sum())
    with open(a.amat) as f:
        n_feat = len(f.readline().split())
    say(log, "rows {} (force {}), n_feat {}".format(len(labels), n_force, n_feat))

    A = np.empty((n_force, n_feat))
    i = 0
    with open(a.amat) as f:
        for row, keep in zip(f, force):
            if keep:
                A[i] = np.fromstring(row, sep=" ")
                i += 1
    bf, wf = b[force], w[force]
    col_norm = np.linalg.norm(A, axis=0)
    kept = np.where(col_norm >= 1.0e-14)[0]
    say(log, "dropping {} zero columns -> width {}".format(n_feat - len(kept), len(kept)))
    A = np.ascontiguousarray(A[:, kept])
    np.savetxt(os.path.join(a.outdir, "kept_columns.txt"), kept, fmt="%d")

    Aw, bw = A * wf[:, None], bf * wf
    G_full = Aw.T @ Aw
    lam = a.ridge * np.trace(G_full) / len(kept)
    say(log, "ridge lambda {:.3e}".format(lam))
    rng = np.random.default_rng(a.seed)
    X = np.empty((len(kept), a.k))
    for k in range(a.k):
        idx = rng.integers(0, len(bw), len(bw))
        As, bs = Aw[idx], bw[idx]
        G = As.T @ As + lam * np.eye(len(kept))
        X[:, k] = np.linalg.solve(G, As.T @ bs)
        say(log, "member {}: train force RMSE {:.4f} ({:.0f} s)".format(
            k, float(np.sqrt(np.mean((A @ X[:, k] - bf) ** 2))), time.time() - t0))
    xm = X.mean(axis=1)
    sigma_ref = float(np.sqrt(np.mean((A @ xm - bf) ** 2)))
    spread = np.std(A @ X, axis=1)
    say(log, "committee-mean model: force RMSE {:.4f}; member spread on training rows: median {:.4f}, "
             "p99 {:.4f}, max {:.4f}".format(sigma_ref, float(np.median(spread)), float(np.percentile(spread, 99)),
                                             float(spread.max())))
    np.save(os.path.join(a.outdir, "committee.npy"), X)
    np.save(os.path.join(a.outdir, "committee_mean.npy"), xm)
    with open(os.path.join(a.outdir, "sigma_ref.txt"), "w") as f:
        f.write("{:.8e}\n".format(sigma_ref))
    say(log, "done ({:.0f} s)".format(time.time() - t0))
    log.close()


if __name__ == "__main__":
    main()
