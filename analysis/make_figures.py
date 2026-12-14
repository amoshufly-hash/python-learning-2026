"""从 results/*.csv 生成图表（SVG，字体用文本而非路径，保证体积小且可搜索）。

用法：python analysis/make_figures.py
输出：results/fig_learning_curves.svg, results/fig_ablation.svg
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 120,
    }
)

ENV_LABEL = {"reach1d": "Reach1D (13 states)", "grid2d": "Grid2D (5×5)", "grid8": "Grid8 (8×8)"}
AGENT_LABEL = {"random": "Random", "rule": "Rule (oracle)", "qlearning": "Tabular Q-learning"}
AGENT_COLOR = {"random": "#9aa0a6", "rule": "#1a73e8", "qlearning": "#d93025"}


def smooth(series: pd.Series, window: int = 20) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


def fig_learning_curves() -> None:
    runs = pd.read_csv(RES / "benchmark_runs.csv")
    envs = ["reach1d", "grid2d", "grid8"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2), sharey=True)

    for ax, env in zip(axes, envs):
        sub = runs[runs["env"] == env]
        for agent in ["random", "rule", "qlearning"]:
            s = smooth(sub[sub["agent"] == agent].groupby("episode")["success"].mean())
            step = max(1, len(s) // 60)  # 降采样，仅影响描点密度，不改变平滑值
            ax.plot(s.index[::step], s.values[::step], label=AGENT_LABEL[agent],
                    color=AGENT_COLOR[agent], lw=1.8 if agent == "qlearning" else 1.3,
                    ls="-" if agent != "random" else "--")
        ax.set_title(ENV_LABEL[env], fontsize=10)
        ax.set_xlabel("Episode")
        ax.set_ylim(-0.03, 1.05)
        ax.axhline(0.9, color="#444", lw=0.6, ls=":")
    axes[0].set_ylabel("Success rate (20-ep moving avg)")
    axes[0].legend(loc="center right", frameon=False, fontsize=8)
    fig.suptitle("Sample efficiency on reachability tasks (5 seeds, 400 episodes)", y=1.06, fontsize=11)
    fig.tight_layout()
    fig.savefig(RES / "fig_learning_curves.svg", bbox_inches="tight")
    plt.close(fig)


def fig_ablation() -> None:
    tab = pd.read_csv(RES / "ablation_table.csv")
    envs = ["reach1d", "grid2d", "grid8"]
    conds = ["none+decay", "none+const", "progress+decay", "progress+const"]
    colors = {"none+decay": "#9aa0a6", "none+const": "#c5c9ce",
              "progress+decay": "#d93025", "progress+const": "#f28b82"}

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    width = 0.2
    xs = range(len(envs))
    for k, cond in enumerate(conds):
        vals = []
        for env in envs:
            row = tab[(tab["env"] == env) & (tab["condition"] == cond)]
            v = float(row["conv_mean"].iloc[0]) if len(row) else float("nan")
            vals.append(v if v > 0 else 0)
        ax.bar([x + (k - 1.5) * width for x in xs], vals, width, label=cond, color=colors[cond])
    ax.set_xticks(list(xs))
    ax.set_xticklabels([ENV_LABEL[e] for e in envs], fontsize=8.5)
    ax.set_ylabel("Episodes to reach 90% success")
    ax.set_title("Reward shaping × exploration schedule (5 seeds)", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(RES / "fig_ablation.svg", bbox_inches="tight")
    plt.close(fig)


def compact(path: Path, ndigits: int = 2) -> None:
    """压缩 SVG：去掉 RDF 元数据，把路径坐标四舍五入到 ndigits 位。

    仅为减小仓库体积，不影响渲染（百像素级图上的 0.01 像素不可见）。
    """
    txt = path.read_text(encoding="utf-8")
    txt = re.sub(r"\s*<metadata>.*?</metadata>", "", txt, flags=re.S)

    def _round(match: "re.Match[str]") -> str:
        body = re.sub(
            r"-?\d+\.\d+",
            lambda m: f"{float(m.group()):.{ndigits}f}".rstrip("0").rstrip("."),
            match.group(1),
        )
        return f'd="{body}"'

    txt = re.sub(r'd="([^"]*)"', _round, txt)
    path.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    fig_learning_curves()
    fig_ablation()
    for f in (RES / "fig_learning_curves.svg", RES / "fig_ablation.svg"):
        compact(f)
    print("figures written to", RES)
