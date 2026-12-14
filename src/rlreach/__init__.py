"""rlreach —— 最小可达性任务上的强化学习基准（环境 / 智能体 / 评测）。

设计原则
---------
1. 环境与智能体解耦：同一套 Agent 代码可在 1D 与 2D 环境间迁移。
2. 奖励可分解：每步返回 tracking / step_cost / bonus 三项，便于诊断"奖励结构是否被
   策略钻了空子"（reward hacking）。
3. 全流程可复现：所有随机性由 seed 控制，落盘 CSV + SVG 图 + 汇总表。
"""

from .envs import Grid2D, Reach1D, make_env
from .agents import RandomAgent, RuleAgent, TabularQAgent, epsilon_linear
from .runner import run_episodes, summarize

__all__ = [
    "Reach1D",
    "Grid2D",
    "make_env",
    "RandomAgent",
    "RuleAgent",
    "TabularQAgent",
    "epsilon_linear",
    "run_episodes",
    "summarize",
]
__version__ = "0.2.0"
