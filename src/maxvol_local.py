"""Pure numpy MaxVol, drop-in for maxvolpy.maxvol.maxvol when maxvolpy is not installable
(maxvolpy needs numpy.distutils, which numpy >= 2 no longer ships).

maxvol(A, tol=1.05, max_iters=300) -> (pivots, C) with C = A @ inv(A[pivots]); same return convention as
maxvolpy. Rank-1 updates of C after each swap (Goreinov et al. 2010), exact recompute every 25 swaps.
Initial pivots from a column-pivoted QR of A.T (deterministic).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg

REFRESH_EVERY = 25


def _initial_pivots(A):
    n, r = A.shape
    piv = scipy.linalg.qr(A.T, mode="r", pivoting=True)[1][:r]
    if np.linalg.matrix_rank(A[piv]) < r:
        raise np.linalg.LinAlgError(f"reference rows have rank < {r}: no square basis exists")
    return np.array(piv, dtype=np.int64)


def maxvol(A, tol=1.05, max_iters=300):
    A = np.asarray(A, dtype=np.float64)
    n, r = A.shape
    if n < r:
        raise ValueError(f"MaxVol needs at least {r} reference rows, got {n}")
    piv = _initial_pivots(A)
    C = A @ np.linalg.inv(A[piv])
    for it in range(max_iters):
        absC = np.abs(C)
        absC[piv, :] = 0.0
        i, j = np.unravel_index(np.argmax(absC), absC.shape)
        if absC[i, j] <= tol:
            break
        row = C[i].copy()
        row[j] -= 1.0
        C -= np.outer(C[:, j], row / C[i, j])
        piv[j] = i
        if (it + 1) % REFRESH_EVERY == 0:
            C = A @ np.linalg.inv(A[piv])
    return piv, A @ np.linalg.inv(A[piv])
