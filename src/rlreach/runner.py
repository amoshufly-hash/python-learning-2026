"""回合循环与指标汇总。"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .agents import BaseAgent
from .envs import _BaseReach


def run_episodes(env: _BaseReach, agent: BaseAgent, episodes: int) -> pd.DataFrame:
    """跑若干回合，返回逐回合明细（含奖励三项分解）。"""
    rows: List[Dict[str, Any]] = []
    for ep in range(episodes):
        agent.reset()
        obs = env.reset()
        ret = 0.0
        steps = 0
        tracking = cost = bonus = 0.0
        done = False
        timed_out = False
        while not done:
            action = agent.act(obs)
            next_obs, reward, done, info = env.step(action)
            agent.observe(obs, action, reward, next_obs, done)
            ret += reward
            steps += 1
            tracking += info["tracking"]
            cost += info["step_cost"]
            bonus += info["bonus"]
            timed_out = bool(info["timeout"])
            obs = next_obs
        rows.append(
            {
                "episode": ep + 1,
                "return": round(ret, 4),
                "steps": steps,
                "success": float(bonus > 0),
                "timeout": float(timed_out),
                "tracking": round(tracking, 4),
                "cost": round(cost, 4),
                "bonus": round(bonus, 4),
            }
        )
    return pd.DataFrame(rows)


def convergence_episode(success: pd.Series, window: int = 20, threshold: float = 0.9) -> int:
    """收敛回合：从该回合起连续 window 个回合的成功率达到 threshold。

    采用前向窗口而非后向滑动窗口，避免“窗口未满即判失败”的截断偏差。
    未出现则返回 -1。
    """
    arr = success.to_numpy(dtype=float)
    n = len(arr)
    if n < window:
        return -1
    for i in range(n - window + 1):
        if arr[i:i + window].mean() >= threshold:
            return i + 1
    return -1


def summarize(df: pd.DataFrame, tail: int = 50, window: int = 20) -> Dict[str, float]:
    """单次运行的汇总指标。

    - success_rate：全程成功率
    - success_tail：最后 tail 个回合的成功率（衡量是否学会，而非是否偶尔成功）
    - conv_episode：收敛回合（-1 表示未收敛）
    - steps_tail：最后 tail 个回合中成功回合的平均步数（策略质量）
    - return_tail：最后 tail 回合的平均回报
    """
    ok = df[df["success"] > 0]
    tail_df = df.tail(tail)
    ok_tail = tail_df[tail_df["success"] > 0]
    return {
        "episodes": int(len(df)),
        "success_rate": round(float(df["success"].mean()), 4),
        "success_tail": round(float(df["success"].tail(tail).mean()), 4),
        "conv_episode": convergence_episode(df["success"], window=window),
        "avg_steps_success": round(float(ok["steps"].mean()), 2) if len(ok) else float("nan"),
        "steps_tail": round(float(ok_tail["steps"].mean()), 2) if len(ok_tail) else float("nan"),
        "return_tail": round(float(df["return"].tail(tail).mean()), 4),
        "timeout_rate": round(float(df["timeout"].mean()), 4),
    }
