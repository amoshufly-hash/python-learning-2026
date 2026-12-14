"""消融实验：奖励塑形 × 探索策略。

两组因子：
    shaping ∈ {none（仅 step_cost+bonus，稀疏）, progress（加轨道跟踪项）}
    explore ∈ {decay（1.0→0.05 线性）, const（固定 0.1）}

输出 results/ablation_runs.csv 与 results/ablation_table.csv。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlreach import TabularQAgent, make_env, run_episodes, summarize  # noqa: E402
from rlreach.agents import QConfig  # noqa: E402
from rlreach.envs import RewardConfig  # noqa: E402

CONDITIONS = [
    ("none+decay", 0.0, "decay"),
    ("none+const", 0.0, "const"),
    ("progress+decay", 0.1, "decay"),
    ("progress+const", 0.1, "const"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", default="reach1d,grid2d,grid8")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    detail_rows: List[Dict] = []
    summary_rows: List[Dict] = []

    for env_name in [e.strip() for e in args.envs.split(",") if e.strip()]:
        for cond, w_track, explore in CONDITIONS:
            for seed in range(args.seeds):
                cfg = RewardConfig(w_tracking=w_track)
                env = make_env(env_name, cfg=cfg, seed=seed)
                q_cfg = QConfig(
                    seed=seed,
                    eps_start=1.0 if explore == "decay" else 0.1,
                    eps_end=0.05 if explore == "decay" else 0.1,
                    decay_frac=0.6,
                )
                agent = TabularQAgent(env.n_states, env.n_actions, cfg=q_cfg, total_episodes=args.episodes)
                df = run_episodes(env, agent, args.episodes)
                df.insert(0, "seed", seed)
                df.insert(0, "condition", cond)
                df.insert(0, "env", env_name)
                detail_rows.append(df)
                row = {"env": env_name, "condition": cond, "seed": seed}
                row.update(summarize(df))
                summary_rows.append(row)

            sub = [r for r in summary_rows if r["env"] == env_name and r["condition"] == cond]
            print(
                f"[{env_name:8s}] {cond:15s} 成功率(后50)={sum(r['success_tail'] for r in sub)/len(sub):.2f} "
                f"收敛回合均值={sum(max(r['conv_episode'],0) for r in sub)/len(sub):.0f}"
            )

    pd.concat(detail_rows, ignore_index=True).to_csv(out / "ablation_runs.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "ablation_summary_raw.csv", index=False)

    agg = (
        summary.groupby(["env", "condition"])
        .agg(
            success_tail_mean=("success_tail", "mean"),
            success_tail_std=("success_tail", "std"),
            conv_mean=("conv_episode", lambda s: s[s > 0].mean() if (s > 0).any() else -1),
            conv_rate=("conv_episode", lambda s: float((s > 0).mean())),
            steps_mean=("steps_tail", "mean"),
            ret_tail_mean=("return_tail", "mean"),
        )
        .round(3)
        .reset_index()
    )
    agg.to_csv(out / "ablation_table.csv", index=False)
    print(f"\n{agg.to_string(index=False)}")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
