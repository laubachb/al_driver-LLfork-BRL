"""Cluster-local D-optimality (local MaxVol bases) for the D-opt selection path.

The standard grade uses one MaxVol basis selected from the whole training matrix. Here the training atoms are
first grouped in descriptor space (no labels are used), one MaxVol basis is selected inside every group, and a
candidate atom is graded against the basis of the group it falls in. A candidate can then be flagged as
extrapolating within its own regime even when the global basis, which is dominated by the largest and most
varied regime, covers it.

NOTE on names: in the AL driver a "cluster" is a molecular fragment cut from an MD frame. To avoid confusion the
descriptor-space clusters of this module are called "groups" throughout.

Protocol (Laubach, Lordi, Lindsey, cluster-local D-optimality), with one change for cost:
  features    per atom, its force rows concatenated (fx, fy, fz), standardized on the training set, then
              projected on the leading n_pca principal components (the reference protocol clusters in the full
              standardized space; that is too expensive for several thousand columns)
  grouping    SpectralClustering(k, nearest-neighbour affinity with 20 neighbours, k-means label assignment)
  merging     a group whose rows cannot support a full-rank square basis is merged into the group with the
              nearest centroid
  assignment  a new atom takes the distance-weighted vote of its 15 nearest training atoms (in PCA space)
  bases       one MaxVol basis per group from the rows of that group's training atoms

fit_local_bases() runs on a compute node (called by run_dopt_maxvol.py, needs scikit-learn).
LocalBases is the light-weight grader used by the driver (numpy only).
"""
from __future__ import print_function

import numpy as np

N_AFFINITY = 20   # neighbours in the spectral-clustering affinity graph
N_ASSIGN   = 15   # training atoms voting on the group of a new atom


def _sample_rows(samples, rps):
    return (np.asarray(samples)[:, None] * rps + np.arange(rps)[None, :]).ravel()


def _merge_small_groups(A, Z, labels, rps, say):
    r = A.shape[1]
    while True:
        ids = np.unique(labels)
        bad = [c for c in ids if np.linalg.matrix_rank(A[_sample_rows(np.where(labels == c)[0], rps)]) < r]
        if not bad:
            break
        if len(ids) == 1:
            raise np.linalg.LinAlgError("training rows have rank < {}: no square basis exists".format(r))
        c = min(bad, key=lambda g: (labels == g).sum())
        cent = {g: Z[labels == g].mean(axis=0) for g in ids}
        target = min((g for g in ids if g != c), key=lambda g: np.linalg.norm(cent[g] - cent[c]))
        say("dopt_local: group {} ({} atoms) cannot support a rank-{} basis; merged into group {}".format(
            c, int((labels == c).sum()), r, target))
        labels = np.where(labels == c, target, labels)
    return np.unique(labels, return_inverse=True)[1]


def fit_local_bases(A, rows_per_sample, k, out_path, n_pca=20, seed=42, tol=1.05, rcond=1.0e-12, say=print):
    """Group the training atoms, select one MaxVol basis per group, write everything to out_path (.npz).

    A : (n_rows, n_cols) training force rows, full column rank, n_rows a multiple of rows_per_sample
        (3 when fx/fy/fz are separate rows, 1 when they are already concatenated into one row per atom).
    Returns the number of groups actually used.
    """
    from sklearn.cluster import SpectralClustering
    from sklearn.utils.extmath import randomized_svd
    try:
        from maxvolpy.maxvol import maxvol
    except ImportError:
        from maxvol_local import maxvol

    A = np.asarray(A, dtype=np.float64)
    rps = int(rows_per_sample)
    if A.shape[0] % rps:
        raise ValueError("{} rows is not a multiple of rows_per_sample={}".format(A.shape[0], rps))
    n = A.shape[0] // rps
    X = A.reshape(n, -1)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0.0] = 1.0
    Xs = ((X - mean) / scale).astype(np.float32)
    n_pca = int(min(n_pca, Xs.shape[1], n - 1))
    _, S, Vt = randomized_svd(Xs, n_components=n_pca, random_state=seed)
    comps = Vt.astype(np.float64)
    Z = (Xs @ Vt.T).astype(np.float64)
    del Xs
    say("dopt_local: {} atoms, feature width {}, {} principal components keep {:.1f}% of the variance".format(
        n, X.shape[1], n_pca, 100.0 * float((S ** 2).sum()) / float(n * X.shape[1])))

    labels = SpectralClustering(n_clusters=int(k), affinity="nearest_neighbors", n_neighbors=N_AFFINITY,
                                assign_labels="kmeans", random_state=seed).fit_predict(Z)
    labels = _merge_small_groups(A, Z, labels, rps, say)
    n_groups = int(labels.max()) + 1

    r = A.shape[1]
    inverses = np.empty((n_groups, r, r))
    pivots = np.empty((n_groups, r), dtype=np.int64)
    for c in range(n_groups):
        rows = _sample_rows(np.where(labels == c)[0], rps)
        piv, _ = maxvol(np.ascontiguousarray(A[rows]), tol)
        piv = np.asarray(piv, dtype=int)
        block = A[rows][piv]
        inverses[c] = np.linalg.pinv(block, rcond=rcond)
        pivots[c] = rows[piv]
        say("dopt_local: group {}: {} atoms ({:.1f}%), basis condition number {:.3e}".format(
            c, int((labels == c).sum()), 100.0 * (labels == c).mean(), np.linalg.cond(block)))

    np.savez(out_path, mean=mean, scale=scale, comps=comps, Z=Z, labels=labels, inverses=inverses,
             pivots=pivots, rows_per_sample=rps)
    say("dopt_local: wrote {} ({} groups)".format(out_path, n_groups))
    return n_groups


class LocalBases(object):
    """Grades atoms against the basis of their own descriptor-space group (file written by fit_local_bases)."""

    def __init__(self, path):
        d = np.load(path)
        self.mean, self.scale, self.comps = d["mean"], d["scale"], d["comps"]
        self.Z, self.labels, self.inverses = d["Z"], d["labels"], d["inverses"]
        self.n_groups = self.inverses.shape[0]
        self._z2 = (self.Z ** 2).sum(axis=1)

    def group(self, fx, fy, fz):
        """Group of one atom from its three force rows."""
        z = ((np.concatenate((fx, fy, fz)) - self.mean) / self.scale) @ self.comps.T
        d2 = self._z2 - 2.0 * (self.Z @ z) + float(z @ z)
        near = np.argpartition(d2, N_ASSIGN)[:N_ASSIGN] if d2.size > N_ASSIGN else np.arange(d2.size)
        w = 1.0 / np.sqrt(np.maximum(d2[near], 1.0e-24))
        return int(np.argmax(np.bincount(self.labels[near], weights=w, minlength=self.n_groups)))

    def scorer(self, component, use_abs, groups_out=None):
        """score(fx, fy, fz) -> atom grade against its own group's basis (same conventions as the global grade:
        component=True grades fx, fy, fz separately and takes the largest; use_abs takes max |a.A^-1|).
        If groups_out is a list, the group of every graded atom is appended to it."""
        def score(fx, fy, fz):
            g = self.group(fx, fy, fz)
            if groups_out is not None:
                groups_out.append(g)
            inv = self.inverses[g]
            vals = [row @ inv for row in (fx, fy, fz)] if component else [np.concatenate((fx, fy, fz)) @ inv]
            return max(float(np.max(np.abs(v))) if use_abs else float(np.max(v)) for v in vals)
        return score
