"""Isolated Mercier spikes: D = smooth - a^2 / (i - x)^2 on the radial grid index i.

VMEC++ profiles contain such poles on single surfaces; their position depends on the
number of Fourier modes. The amplitude a varies smoothly with the shape, so it can be
driven to zero like any other residual, unlike the raw spike values.
"""
import numpy as np


def split(D):
    """Return (profile with spikes replaced by interpolation, [(a, x), ...])."""
    D = np.asarray(D, float); n = len(D); P = np.pad(D, 8, mode="edge")
    med = np.array([np.median(P[i:i + 17]) for i in range(n)]); d = med - D
    clean = D.copy(); out = []; idx = np.arange(n)
    for i in range(3, n - 2):  # near the axis the profile itself is steep
        if d[i] > .004 and d[i] >= d[i - 1] and d[i] >= d[i + 1]:
            lo, hi = max(i - 6, 0), min(i + 6, n - 1); sm = np.interp(i, [lo, hi], [D[lo], D[hi]])
            q = [1 / np.sqrt(max(sm - D[j], 1e-7)) for j in (i - 1, i, i + 1)]
            j = 1 if q[2] < q[0] else -1; s = q[1] + (q[2] if j == 1 else q[0])
            out.append((1 / s, i + j * q[1] / s)); w = (idx > lo) & (idx < hi)
            clean[w] = np.interp(idx[w], [lo, hi], [D[lo], D[hi]])
    return clean, out
