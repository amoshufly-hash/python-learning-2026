"""可达性任务环境：一维直线（Reach1D）与二维栅格（Grid2D）。

接口与 Gym 保持同构但更小：reset() -> obs，step(a) -> (obs, reward, done, info)。
奖励按三项分解，info 中同时给出分解值，便于做“奖励结构诊断”。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np


@dataclass
class RewardConfig:
    """奖励三项的可调参数。"""

    w_tracking: float = 0.1   # 每前进一格（曼哈顿距离减少 1）的跟踪奖励
    step_cost: float = 0.01   # 每步时间成本
    bonus: float = 1.0        # 到达目标的一次性奖金
    max_steps: int = 60       # 每回合步数上限（防死循环）

    def as_dict(self) -> Dict[str, float]:
        return {
            "w_tracking": self.w_tracking,
            "step_cost": self.step_cost,
            "bonus": self.bonus,
            "max_steps": self.max_steps,
        }


class _BaseReach:
    """所有可达性环境的公共骨架。"""

    n_actions: int = 0
    action_names: Tuple[str, ...] = ()

    def __init__(self, cfg: RewardConfig | None = None, seed: int | None = None) -> None:
        self.cfg = cfg or RewardConfig()
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.start = 0

    # ---- 子类必须实现 ----
    def _reset_state(self) -> None:  # pragma: no cover - 抽象
        raise NotImplementedError

    def _dist(self) -> int:  # pragma: no cover - 抽象
        raise NotImplementedError

    def _apply(self, action: int) -> None:  # pragma: no cover - 抽象
        raise NotImplementedError

    def _obs(self) -> Any:  # pragma: no cover - 抽象
        raise NotImplementedError

    # ---- 公共流程 ----
    def reset(self) -> Any:
        self.t = 0
        self._reset_state()
        return self._obs()

    def step(self, action: int) -> Tuple[Any, float, bool, Dict[str, float]]:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"非法动作 {action}，取值应为 [0, {self.n_actions - 1}]")

        d_before = self._dist()
        self._apply(action)
        d_after = self._dist()

        tracking = self.cfg.w_tracking * (d_before - d_after)
        cost = -self.cfg.step_cost
        done = d_after == 0
        bonus = self.cfg.bonus if done else 0.0

        reward = tracking + cost + bonus
        self.t += 1
        timeout = self.t >= self.cfg.max_steps and not done
        info: Dict[str, float] = {
            "tracking": round(tracking, 4),
            "step_cost": round(cost, 4),
            "bonus": round(bonus, 4),
            "dist": float(d_after),
            "timeout": float(timeout),
        }
        return self._obs(), round(reward, 4), done or timeout, info

    def render(self) -> str:  # pragma: no cover - 仅用于人眼调试
        raise NotImplementedError


class Reach1D(_BaseReach):
    """一维直线到达：位置 0..n-1，目标在最右端，起点随机落在左侧 4 格内。

    动作：0=原地等待，1=右移，2=左移。
    """

    action_names = ("stay", "right", "left")
    n_actions = 3

    def __init__(self, n: int = 13, cfg: RewardConfig | None = None, seed: int | None = None) -> None:
        super().__init__(cfg, seed)
        if n < 4:
            raise ValueError("n 至少为 4")
        self.n = n
        self.goal = n - 1
        self.pos = 0
        self.n_states = n

    def _reset_state(self) -> None:
        self.pos = int(self.rng.integers(0, 4))
        self.start = self.pos

    def _dist(self) -> int:
        return abs(self.goal - self.pos)

    def _apply(self, action: int) -> None:
        if action == 1:
            self.pos = min(self.goal, self.pos + 1)
        elif action == 2:
            self.pos = max(0, self.pos - 1)

    def _obs(self) -> int:
        return self.pos

    def render(self) -> str:
        row = ["·"] * self.n
        row[self.goal] = "G"
        row[self.pos] = "A"
        return "".join(row)


class Grid2D(_BaseReach):
    """二维栅格到达：size×size，目标固定在右下角，起点在三个角落中随机。

    动作：0=上，1=下，2=左，3=右，4=等待。
    """

    action_names = ("up", "down", "left", "right", "stay")
    n_actions = 5

    def __init__(self, size: int = 5, cfg: RewardConfig | None = None, seed: int | None = None) -> None:
        super().__init__(cfg, seed)
        if size < 3:
            raise ValueError("size 至少为 3")
        self.size = size
        self.n_states = size * size
        self.goal = (size - 1, size - 1)
        self.row = 0
        self.col = 0

    def _reset_state(self) -> None:
        corners = [(0, 0), (0, self.size - 1), (self.size - 1, 0)]
        self.row, self.col = corners[int(self.rng.integers(0, len(corners)))]
        self.start = self.row * self.size + self.col

    def _dist(self) -> int:
        return abs(self.goal[0] - self.row) + abs(self.goal[1] - self.col)

    def _apply(self, action: int) -> None:
        dr, dc = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}[action]
        self.row = min(self.size - 1, max(0, self.row + dr))
        self.col = min(self.size - 1, max(0, self.col + dc))

    def _obs(self) -> int:
        return self.row * self.size + self.col

    def render(self) -> str:
        lines = []
        for r in range(self.size):
            chars = []
            for c in range(self.size):
                if (r, c) == self.goal:
                    chars.append("G")
                elif (r, c) == (self.row, self.col):
                    chars.append("A")
                else:
                    chars.append("·")
            lines.append("".join(chars))
        return "\n".join(lines)


def make_env(name: str, cfg: RewardConfig | None = None, seed: int | None = None) -> _BaseReach:
    """按名字构造环境，便于实验脚本做统一循环。"""
    name = name.lower()
    if name in ("reach1d", "1d"):
        return Reach1D(cfg=cfg, seed=seed)
    if name in ("grid2d", "2d"):
        return Grid2D(size=5, cfg=cfg, seed=seed)
    if name in ("grid8", "8x8"):
        return Grid2D(size=8, cfg=cfg, seed=seed)
    raise ValueError(f"未知环境：{name}")
