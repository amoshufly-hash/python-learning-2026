"""生成两张体积很小的 SVG（学习曲线 + 消融柱状图），直接手写 SVG。

为什么不用 matplotlib 出图后直接入库：它的 SVG 会带上大量 style 属性与坐标精度，
一张三面板曲线图 30 KB，仓库里不好读也不好看 diff。这里只用 <polyline> / <rect> / <text>，
两张图合计约 10 KB，文字可搜索、坐标可审阅。输出只依赖 stdlib + 两张汇总 CSV。
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "benchmark_runs.csv"
ABLATION = ROOT / "results" / "ablation_table.csv"
OUT = ROOT / "results" / "fig_learning_curves.svg"
OUT_AB = ROOT / "results" / "fig_ablation.svg"

ENVS = [("reach1d", "Reach1D (13 states)"), ("grid2d", "Grid2D 5x5 (25)"), ("grid8", "Grid8 8x8 (64)")]
AGENTS = [("random", "#94a3b8", "Random"), ("rule", "#0f766e", "Rule (upper bound)"), ("qlearning", "#b91c1c", "Q-learning")]
CONDS = [
    ("none+decay", "#cbd5e1", "sparse, decay ε"),
    ("none+const", "#94a3b8", "sparse, ε=0.1"),
    ("progress+decay", "#f87171", "shaped, decay ε"),
    ("progress+const", "#b91c1c", "shaped, ε=0.1"),
]

W, H = 960, 360
PAD_L, PAD_R, PAD_T, PAD_B = 46, 12, 58, 44
GAP = 26
Y_MAX = 1.08


def load():
    rows = []
    with RUNS.open() as fh:
        for r in csv.DictReader(fh):
            rows.append((r["env"], r["agent"], int(r["seed"]), int(r["episode"]), float(r["success"])))
    return rows


def smooth(series, window=20):
    """20 回合滑动平均，压住单回合随机性。"""
    out, acc = [], []
    for v in series:
        acc.append(v)
        if len(acc) > window:
            acc.pop(0)
        out.append(sum(acc) / len(acc))
    return out


def curves(rows, env, agent):
    seeds = sorted({r[2] for r in rows if r[0] == env and r[1] == agent})
    out = []
    for seed in seeds:
        ser = [r[4] for r in sorted((r for r in rows if r[0] == env and r[1] == agent and r[2] == seed),
                                    key=lambda r: r[3])]
        out.append(smooth(ser))
    return out


def main():
    rows = load()
    panel_w = (W - PAD_L - PAD_R - 2 * GAP) / 3
    plot_h = H - PAD_T - PAD_B
    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    for idx, (env, title) in enumerate(ENVS):
        x0 = PAD_L + idx * (panel_w + GAP)
        y0 = PAD_T + plot_h
        parts.append(f'<rect x="{x0:.0f}" y="{PAD_T}" width="{panel_w:.0f}" height="{plot_h:.0f}" '
                     f'fill="#fbfbfc" stroke="#d7dbdf" stroke-width="1"/>')
        for frac in (0.25, 0.5, 0.75, 1.0):
            y = y0 - plot_h * frac
            parts.append(f'<line x1="{x0:.0f}" y1="{y:.0f}" x2="{x0 + panel_w:.0f}" y2="{y:.0f}" '
                         f'stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{x0 + panel_w / 2:.0f}" y="46" font-size="13" '
                     f'fill="#111827" text-anchor="middle">{title}</text>')
        parts.append(f'<text x="{x0 + panel_w / 2:.0f}" y="{H - 12}" font-size="11" fill="#6b7280" '
                     f'text-anchor="middle">episode (20-ep moving average)</text>')
        if idx == 0:
            for tick in (0, 100, 200, 300, 400):
                x = x0 + panel_w * tick / 400
                parts.append(f'<text x="{x:.0f}" y="{y0 + 15}" font-size="10" fill="#6b7280" '
                             f'text-anchor="middle">{tick}</text>')
            for val in (0, 0.25, 0.5, 0.75, 1.0):
                y = y0 - plot_h * val / Y_MAX
                parts.append(f'<text x="{x0 - 8}" y="{y + 3:.0f}" font-size="10" fill="#6b7280" '
                             f'text-anchor="end">{val:g}</text>')

        for agent, color, _label in AGENTS:
            cs = curves(rows, env, agent)
            n = min(len(c) for c in cs)
            mean = [sum(c[i] for c in cs) / len(cs) for i in range(n)]
            pts = []
            for i in range(0, n, 20):
                x = x0 + panel_w * i / (n - 1)
                y = y0 - plot_h * min(max(mean[i], 0.0), 1.0) / Y_MAX
                pts.append(f"{x:.1f},{y:.1f}")
            width = 2.2 if agent == "qlearning" else 1.5
            dash = ' stroke-dasharray="6 3"' if agent == "rule" else ""
            parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" '
                         f'stroke-width="{width}" stroke-linejoin="round"{dash}/>')

    lx = PAD_L
    for agent, color, label in AGENTS:
        parts.append(f'<line x1="{lx}" y1="22" x2="{lx + 18}" y2="22" stroke="{color}" stroke-width="2.4"/>')
        parts.append(f'<text x="{lx + 23}" y="26" font-size="11" fill="#374151">{label}</text>')
        lx += 36 + 6.4 * len(label)
    parts.append("</svg>")

    OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"written {OUT} ({OUT.stat().st_size} bytes)")
    ablation()


def ablation():
    """消融柱状图：达成 90% 成功所需回合（越低越快）。"""
    with ABLATION.open() as fh:
        rows = {(r["env"], r["condition"]): float(r["conv_mean"]) for r in csv.DictReader(fh)}

    W, H = 720, 280
    pad_l, pad_t, pad_b = 52, 46, 58
    plot_w, plot_h = W - pad_l - 16, H - pad_t - pad_b
    vmax = 120.0
    group_w = plot_w / 3
    bar_w = group_w / 5.4
    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="22" font-size="12" fill="#111827">'
        f'Episodes to reach 90% success (lower is faster)</text>',
    ]
    lx = pad_l
    for _key, color, label in CONDS:
        parts.append(f'<rect x="{lx}" y="32" width="10" height="10" fill="{color}"/>')
        parts.append(f'<text x="{lx + 14}" y="41" font-size="10" fill="#374151">{label}</text>')
        lx += 30 + 5.6 * len(label)

    y0 = pad_t + plot_h
    parts.append(f'<line x1="{pad_l}" y1="{y0}" x2="{pad_l + plot_w}" y2="{y0}" stroke="#9ca3af"/>')
    for val in (0, 30, 60, 90, 120):
        y = y0 - plot_h * val / vmax
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
                     f'stroke="#eef0f2"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 3:.1f}" font-size="10" fill="#6b7280" '
                     f'text-anchor="end">{val}</text>')

    for gi, (env, title) in enumerate(ENVS):
        gx = pad_l + gi * group_w
        parts.append(f'<text x="{gx + group_w / 2:.0f}" y="{y0 + 18}" font-size="11" fill="#374151" '
                     f'text-anchor="middle">{title.split(" (")[0]}</text>')
        for ci, (cond, color, _label) in enumerate(CONDS):
            val = rows[(env, cond)]
            h = plot_h * min(val, vmax) / vmax
            x = gx + group_w / 2 - 2 * bar_w + ci * bar_w * 1.12
            parts.append(f'<rect x="{x:.1f}" y="{y0 - h:.1f}" width="{bar_w * 0.9:.1f}" height="{h:.1f}" '
                         f'fill="{color}"/>')
            parts.append(f'<text x="{x + bar_w * 0.45:.1f}" y="{y0 - h - 4:.1f}" font-size="9" '
                         f'fill="#4b5563" text-anchor="middle">{val:g}</text>')

    parts.append(f'<text x="{pad_l + plot_w / 2:.0f}" y="{H - 12}" font-size="10" fill="#6b7280" '
                 f'text-anchor="middle">5 seeds x 400 episodes; bar = mean over seeds</text>')
    parts.append("</svg>")
    OUT_AB.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"written {OUT_AB} ({OUT_AB.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
