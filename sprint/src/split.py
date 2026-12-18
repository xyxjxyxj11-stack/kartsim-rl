import sys

import numpy as np


def measure(q, g):
    p = q[:, [1, 3]]
    vel = q[:, [5, 6]]
    s = np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=1).cumsum()
    s = s / s[-1] * (len(g) - 1)
    for i in range(10):
        line = g[np.clip(s.round().astype(int), 0, len(g) - 1)]
        s = np.clip(s.round(), 0, len(g) - 1) + ((p - line[:, :2]) * line[:, 2:4]).sum(
            1
        )
    d = ((p - line[:, :2]) * line[:, [3, 2]] * [-1, 1]).sum(1)
    v = np.linalg.norm(vel, axis=1)
    e = np.arctan2(
        (vel * line[:, [3, 2]] * [-1, 1]).sum(1), (vel * line[:, 2:4]).sum(1)
    )
    return np.stack([s, d, v, e], axis=1)


def load(q, g, s):
    a = np.loadtxt(q, ndmin=2)
    p = measure(a, g)
    b = np.column_stack((p[:, 1:], a[:, [0, 9, 10, 11, 12, 15, 16, 26]]))
    r = np.stack([np.interp(s, p[:, 0], x) for x in b.T], axis=1)
    r[:, 3] *= 0.001
    return r


def summary(files, step=200):
    g = np.loadtxt("runs/line")
    s = np.r_[np.arange(0, len(g), step), len(g) - 1]
    v = [load(f, g, s) for f in files]
    print(" rank by elapsed seconds and last segment vs", files[0], *files[1:])
    for i in range(1, len(s)):
        print(
            f"{s[i]:4d} {v[0][i, 3]:5.2f} "
            + " ".join(
                f"{a[i, 1]:4.1f}/{a[i, 4] + a[i, 5] + 0.00035 * a[i, 7]:.1f} {(a[i, 3] - a[i - 1, 3]) - (v[0][i, 3] - v[0][i - 1, 3]):+.2f}"
                for a in v[1:]
            )
        )
    print("totals", *[round(a[-1, 3], 3) for a in v])


if __name__ == "__main__":
    summary(sys.argv[2:], int(sys.argv[1]))
