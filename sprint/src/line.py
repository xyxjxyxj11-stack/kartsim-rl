"""Elastic racing line in perpendicular strips based on a clean PPO drive."""

import json
import sys

import numpy as np


def norm(p):
    return np.linalg.norm(p, axis=-1)


def arclen(p):
    return np.cumsum(norm(np.diff(p, axis=0, prepend=p[:1])))


def interp(s, l, p):
    return np.stack([np.interp(s, l, a) for a in p.T], axis=1)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def unit(d):
    return d / np.maximum(norm(d), 1e-8)[:, None]


def R(d):
    return np.stack([-d[:, 1], d[:, 0]], axis=1)


def dist(p, n, wall):
    a = wall[:, 0]
    b = wall[:, 1] - a
    u = a[None, :, :] - p[:, None, :]
    den = cross(n[:, None, :], b[None, :, :])
    den[abs(den) < 1e-7] = 1e-7
    t = cross(u, b[None, :, :]) / den
    z = cross(u, n[:, None, :]) / den
    keep = (z >= 0) & (z <= 1)
    return np.max(np.where(keep & (t < 0), t, -24), axis=1), np.min(
        np.where(keep & (t > 0), t, 24), axis=1
    )


def line(a, name, k=19, margin=2.2):
    p = a[:, [1, 3]]
    l = arclen(p)
    from kartsim_gym import runtime
    from kartsim_gym.render import track_map

    w = runtime.workspace(("village_R01",), auto_setup=False)
    track_map(w, "village_R01")
    g = json.loads((w.client / "village_R01-kartsim-gym-map.json").read_text())
    w = np.array(g["wall"]).reshape(-1, 3, 2)
    w = np.concatenate([w[:, [0, 1]], w[:, [0, 2]], w[:, [1, 2]]])
    w = w[norm(w[:, 1] - w[:, 0]) > 0.04]
    step = 4.0
    s = np.arange(0, l[-1], step)
    c = interp(s, l, p)
    n = R(unit(interp(s + 7, l, p) - interp(s - 7, l, p)))
    lo, hi = np.hstack(
        [
            np.stack(dist(c[i : i + 150], n[i : i + 150], w))
            for i in range(0, len(n), 150)
        ]
    )
    lo = np.minimum(lo + margin, 0)
    hi = np.maximum(hi - margin, 0)
    lo[0] = hi[0] = 0
    # Minimise path length and bending energy by projected Nesterov iterations.
    x = np.zeros(len(s))
    y = x.copy()
    q = (k / step) ** 2
    for i in range(1800):
        z = c + n * y[:, None]
        d = np.diff(z, axis=0)
        d1 = unit(d) * step
        d2 = np.diff(d, axis=0)
        d1[1:] += d2 * q
        d1[:-1] -= d2 * q
        grad = np.zeros_like(z)
        grad[1:] += d1
        grad[:-1] -= d1
        u = np.clip(y - (grad * n).sum(axis=1) / ((5 + 16 * q) * 1.03), lo, hi)
        y = u + (u - x) * 0.977
        x = u
    z = c + n * x[:, None]
    left = c + n * lo[:, None]
    right = c + n * hi[:, None]
    l2 = arclen(z)
    samples = np.arange(0, l2[-1], 1.0)
    pos = interp(samples, l2, z)
    f = unit(interp(samples + 4, l2, z) - interp(samples - 4, l2, z))
    left, right = dist2(pos, R(f), w)
    bend = cross(np.roll(f, 5, 0), np.roll(f, -5, 0)) / 10
    bend[:6] = bend[-6:] = 0
    print(
        "length",
        l[-1],
        l2[-1],
        "bound min",
        min(-left.min(), right.min()),
        "max curve",
        max(abs(bend)),
    )
    np.savetxt(name, np.column_stack([pos, f, left, right, bend]), fmt="%.6f")


def dist2(p, n, w):
    return np.hstack(
        [
            np.stack(dist(p[i : i + 150], n[i : i + 150], w))
            for i in range(0, len(n), 150)
        ]
    )


if __name__ == "__main__":
    line(np.loadtxt(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
