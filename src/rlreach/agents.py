"""智能体：随机基线、解析规则基线、表格法 Q-learning。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


class BaseAgent:
    """所有智能体的统一接口：act(obs) -> action；observe(...) 用于在线学习。"""

    name = "base"

    def reset(self) -> None:
        """每个回合开始时调用。"""

    def act(self, obs: Any, explore: bool = True) -> int:
        raise NotImplementedError

    def observe(self, obs: Any, action: int, reward: float, next_obs: Any, done: bool) -> None:
        """离线/在线学习钩子；无学习能力的智能体留空。"""


class RandomAgent(BaseAgent):
    """均匀随机策略：用来给出“什么都不学”的下界。"""

    name = "random"

    def __init__(self, n_actions: int, seed: int | None = None) -> None:
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs: Any, explore: bool = True) -> int:
        return int(self.rng.integers(0, self.n_actions))


class RuleAgent(BaseAgent):
    """解析规则基线：已知目标位置的贪心策略（不作学习，作为上界参考）。

    对 1D：看到位置 < 目标就右移，否则等待。
    对 2D：先在行方向对齐，再在列方向对齐。
    """

    name = "rule"

    def __init__(self, n_actions: int, goal_state: int, grid: Optional[int] = None) -> None:
        self.n_actions = n_actions
        self.goal_state = goal_state
        self.grid = grid  # 一维环境为 None

    def act(self, obs: Any, explore: bool = True) -> int:
        if self.grid is None:
            return 1 if obs < self.goal_state else 0
        size = self.grid
        row, col = divmod(int(obs), size)
        g_row, g_col = divmod(self.goal_state, size)
        if row < g_row:
            return 1  # down
        if row > g_row:
            return 0  # up
        if col < g_col:
            return 3  # right
        if col > g_col:
            return 2  # left
        return 4  # stay


def epsilon_linear(
    episode: int,
    total_episodes: int,
    start: float = 1.0,
    end: float = 0.05,
    decay_frac: float = 0.6,
) -> float:
    """线性衰减的探索率：在前 decay_frac 比例的回合内从 start 降到 end，之后保持 end。"""
    if total_episodes <= 0:
        raise ValueError("total_episodes 必须为正")
    switch = max(1, int(total_episodes * decay_frac))
    if episode >= switch:
        return end
    ratio = episode / switch
    return start + (end - start) * ratio


@dataclass
class QConfig:
    alpha: float = 0.1       # 学习率
    gamma: float = 0.95      # 折扣因子
    eps_start: float = 1.0
    eps_end: float = 0.05
    decay_frac: float = 0.6
    seed: int | None = None


class TabularQAgent(BaseAgent):
    """表格法 Q-learning（ε-greedy + TD(0) 更新）。

    状态为离散整数下标，Q 表形状 (n_states, n_actions)。
    """

    name = "qlearning"

    def __init__(self, n_states: int, n_actions: int, cfg: QConfig | None = None,
                 total_episodes: int = 300) -> None:
        self.cfg = cfg or QConfig()
        self.n_states = n_states
        self.n_actions = n_actions
        self.total_episodes = total_episodes
        self.q = np.zeros((n_states, n_actions), dtype=float)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.episode = 0
        self.epsilon = self.cfg.eps_start

    def reset(self) -> None:
        self.episode += 1
        self.epsilon = epsilon_linear(
            self.episode - 1,
            self.total_episodes,
            self.cfg.eps_start,
            self.cfg.eps_end,
            self.cfg.decay_frac,
        )

    def act(self, obs: Any, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        row = self.q[int(obs)]
        # 平局时随机打破，避免恒定偏向动作 0
        best = np.flatnonzero(row == row.max())
        return int(self.rng.choice(best))

    def observe(self, obs: Any, action: int, reward: float, next_obs: Any, done: bool) -> None:
        s, a, s2 = int(obs), int(action), int(next_obs)
        target = reward if done else reward + self.cfg.gamma * float(self.q[s2].max())
        self.q[s, a] += self.cfg.alpha * (target - self.q[s, a])

    @property
    def greedy_policy(self) -> np.ndarray:
        return self.q.argmax(axis=1)
