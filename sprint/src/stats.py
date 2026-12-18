import sys

import numpy as np


def summary(path):
    a = np.loadtxt(path)
    dt = a[1, 0] - a[0, 0]
    d = np.hypot(a[:, 5], a[:, 6]) * 0.001 * dt
    return [
        a[-1, 0],
        d.sum(),
        a[:, 4].mean(),
        np.sum(a[:, 23]),
        *[(a[:, 11] == v).sum() * 0.001 * dt for v in (0, 2, 3, 10)],
        np.sum(a[:, 29]) * 0.001 * dt,
    ]


def blocks(path):
    a = np.loadtxt(path)
    dt = a[1, 0] - a[0, 0]

    def calc(b):
        t = len(b) * dt * 0.001
        d = np.hypot(b[:, 5], b[:, 6]).sum() * 0.001 * dt
        return (
            t,
            d,
            d * 3.6 / t,
            b[:, 4].min(),
            *[0.001 * dt * (b[:, 11] == v).sum() for v in (0, 2, 3, 10)],
            b[-1, 9] + b[-1, 10],
            0.001 * dt * b[:, 29].sum(),
        )

    i = 0
    for lap in (1, 2):
        for start, end in zip(
            [0, 4, 7, 12, 16, 21, 26, 29, 34, 38, 43, 48, 52],
            [4, 7, 12, 16, 21, 26, 29, 34, 38, 43, 48, 52, 61],
        ):
            j = (
                np.argmax((a[:, 8] > lap) | ((a[:, 8] == lap) & (a[:, 7] >= end)))
                if end < 61 or lap == 1
                else len(a)
            )
            if j <= i:
                break
            print(
                f"{lap} {start:2} {end:2}  {a[j - 1, 0] * 0.001:5.2f}   "
                + " ".join(f"{x:5.2f}" for x in calc(a[i:j]))
            )
            i = j


if __name__ == "__main__":
    for x in sys.argv[1:]:
        print(x, *[round(i, 2) for i in summary(x)])
        if len(sys.argv) == 2:
            blocks(x)
