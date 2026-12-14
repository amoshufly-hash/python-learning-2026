"""基准实验：环境 × 智能体 × 随机种子，输出逐回合明细与跨种子汇总。

用法：
    python experiments/benchmark.py --episodes 400 --seeds 5
    python experiments/benchmark.py --envs reach1d --episodes 100 --seeds 1   # 快速冒烟
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rlreach import RandomAgent, RuleAgent, TabularQAgent, make_env, run_episodes, summarize  # noqa: E402
from rlreach.agents import QConfig  # noqa: E402


def build_agents(env, episodes: int, seed: int):
    """按环境构造三个智能体；rule 为解析上界参考，qlearning 为被考察对象。"""
    is_2d = env.n_actions == 5
    goal_state = env.goal[0] * env.size + env.goal[1] if is_2d else env.goal
    return [
        RandomAgent(env.n_actions, seed=seed),
        RuleAgent(env.n_actions, goal_state=goal_state, grid=env.size if is_2d else None),
        TabularQAgent(
            env.n_states,
            env.n_actions,
            cfg=QConfig(seed=seed),
            total_episodes=episodes,
        ),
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
        for seed in range(args.seeds):
            env = make_env(env_name, seed=seed)
            for agent in build_agents(env, args.episodes, seed):
                df = run_episodes(env, agent, args.episodes)
                df.insert(0, "seed", seed)
                df.insert(0, "agent", agent.name)
                df.insert(0, "env", env_name)
                detail_rows.append(df)
                row = {"env": env_name, "agent": agent.name, "seed": seed}
                row.update(summarize(df))
                summary_rows.append(row)
                print(
                    f"[{env_name:8s}] seed={seed} agent={agent.name:10s} "
                    f"success_tail={row['success_tail']:.2f} conv={row['conv_episode']:>4} "
                    f"steps={row['steps_tail']}"
                )

    detail = pd.concat(detail_rows, ignore_index=True)
    detail.to_csv(out / "benchmark_runs.csv", index=False)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "benchmark_summary_raw.csv", index=False)

    agg = (
        summary.groupby(["env", "agent"])
        .agg(
            success_tail_mean=("success_tail", "mean"),
            success_tail_std=("success_tail", "std"),
            conv_mean=("conv_episode", "mean"),
            conv_std=("conv_episode", "std"),
            steps_mean=("steps_tail", "mean"),
            steps_std=("steps_tail", "std"),
            ret_tail_mean=("return_tail", "mean"),
        )
        .round(3)
        .reset_index()
    )
    agg.to_csv(out / "benchmark_table.csv", index=False)

    print("\n=== 跨种子汇总（mean±std）===")
    for _, r in agg.iterrows():
        print(
            f"{r['env']:8s} {r['agent']:10s} "
            f"成功率(后50回合)={r['success_tail_mean']:.2f}±{r['success_tail_std']:.2f}  "
            f"收敛回合={r['conv_mean']:.0f}  平均步数={r['steps_mean']:.1f}"
        )
    print(f"\n明细与汇总已写入 {out}")


if __name__ == "__main__":
    main()
