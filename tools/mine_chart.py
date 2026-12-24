"""Print the benchmark chart as a self-contained SVG on stdout."""

if __package__:
    from . import records
else:
    import records


def render():
    meta, runs = records.catalog()
    data = records.mine_splits(meta, runs)
    gates, before, after = data[-1]
    assert (gates, before, after) == (263, 183984, 181744)
    points = [(96 + 958 * i / gates, 396 - 0.108 * (a - b)) for i, a, b in data]
    path = "M" + " L".join(f"{x:.2f} {y:.2f}" for x, y in points)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1152" height="480" viewBox="0 0 1152 480" role="img" aria-labelledby="title desc">',
        '<title id="title">Mine run, cumulative time saved in seconds</title>',
        '<desc id="desc">Against a 3:03.984 baseline, the new run leads by 1.088 seconds at gate 109 and finishes in 3:01.744, 2.240 seconds faster.</desc>',
        '<defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="#56e1c3" stop-opacity=".35"/><stop offset="1" stop-color="#56e1c3" stop-opacity=".035"/></linearGradient></defs>',
        '<rect width="1152" height="480" rx="20" fill="#101d2b"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#eef7ff">',
        '<rect x="42" y="33" width="5" height="58" rx="2" fill="#59dfc1"/>',
        '<text x="64" y="54" font-weight="700" font-size="30">Time saved at each gate</text>',
        '<text x="64" y="89" fill="#b3c5d6" font-size="20">mine_R05  /  Kart 1449  /  One lap  /  16 ms steps</text>',
        '<text x="1106" y="54" font-weight="700" font-size="30" text-anchor="end" fill="#ffcd79">2.240 s faster</text>',
        '<text x="1106" y="89" font-size="20" fill="#ccdae7" text-anchor="end">3:03.984 → 3:01.744</text>',
    ]
    for i in range(6):
        y = 396 - 54 * i
        svg.extend(
            [
                f'<path d="M96 {y}H1054" stroke="#334657"/>',
                f'<text x="77" y="{y + 6}" font-size="17" text-anchor="end" fill="#c1d1df">{i / 2:.1f} s</text>',
            ]
        )
    for idx in (0, 40, 80, 120, 160, 200, 240, 263):
        x = points[idx][0]
        label = "Start" if idx == 0 else "263" if idx == 263 else str(idx)
        svg.append(
            f'<text x="{x:.2f}" y="426" font-size="18" text-anchor="middle" fill="#c1d1df">{label}</text>'
        )
    svg.append(
        '<text x="575" y="462" font-size="18" text-anchor="middle" fill="#b3c5d6">Gate number</text>'
    )
    svg.append(f'<path d="{path} V396 H96 Z" fill="url(#area)"/>')
    svg.append(
        f'<path d="{path}" stroke="#59dfc1" fill="none" stroke-width="3.8" stroke-linejoin="round"/>'
    )
    for i in (40, 109, 204, 263):
        x, y = points[i]
        _, a, b = data[i]
        color = "#ffcd79" if i == 263 else "#b2fae7"
        label = f"Gate {i}   +{(a - b) / 1000:.3f} s"
        if i != 263:
            svg.append(
                f'<text x="{x - 4:.2f}" y="{y - 29:.2f}" fill="{color}" font-size="19" text-anchor="middle" font-weight="bold">{label}</text>'
            )
        else:
            svg.append(
                f'<text x="{x + 39:.2f}" y="{y + 7:.2f}" fill="{color}" font-size="18" text-anchor="middle" font-weight="bold">Finish</text>'
            )
        svg.append(
            f'<path d="M{x:.2f} {y:.2f}V396" stroke="{color}" stroke-opacity=".52" stroke-dasharray="5 6"/>'
        )
        svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.5" fill="{color}" stroke="#101d2b" stroke-width="2"/>'
        )
    return "\n".join(svg + ["</g></svg>"])


if __name__ == "__main__":
    print(render())
