"""智能体与指标测试：Q 更新公式、探索率调度、收敛判定。"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlreach.agents import QConfig, RandomAgent, RuleAgent, TabularQAgent, epsilon_linear  # noqa: E402
from rlreach.runner import convergence_episode, summarize  # noqa: E402


class TestEpsilonSchedule(unittest.TestCase):
    def test_start_value(self):
        self.assertAlmostEqual(epsilon_linear(0, 100, 1.0, 0.05, 0.6), 1.0)

    def test_reaches_end_and_holds(self):
        self.assertAlmostEqual(epsilon_linear(60, 100, 1.0, 0.05, 0.6), 0.05)
        self.assertAlmostEqual(epsilon_linear(99, 100, 1.0, 0.05, 0.6), 0.05)

    def test_monotone_decreasing(self):
        vals = [epsilon_linear(e, 100) for e in range(0, 61, 5)]
        self.assertTrue(all(a >= b for a, b in zip(vals, vals[1:])))


class TestTabularQ(unittest.TestCase):
    def test_update_uses_td_target(self):
        cfg = QConfig(alpha=0.5, gamma=0.9, seed=0)
        agent = TabularQAgent(n_states=4, n_actions=2, cfg=cfg, total_episodes=10)
        agent.q[3, 1] = 2.0  # 下一状态的最大值
        agent.observe(obs=0, action=1, reward=1.0, next_obs=3, done=False)
        expected = 0.5 * (1.0 + 0.9 * 2.0)
        self.assertAlmostEqual(agent.q[0, 1], expected, places=6)

    def test_terminal_update_has_no_bootstrap(self):
        cfg = QConfig(alpha=1.0, gamma=0.9, seed=0)
        agent = TabularQAgent(n_states=4, n_actions=2, cfg=cfg, total_episodes=10)
        agent.q[3, 1] = 99.0
        agent.observe(obs=0, action=1, reward=1.0, next_obs=3, done=True)
        self.assertAlmostEqual(agent.q[0, 1], 1.0, places=6)

    def test_greedy_after_learning_picks_best_action(self):
        agent = TabularQAgent(n_states=3, n_actions=3, cfg=QConfig(seed=0), total_episodes=10)
        agent.q[1] = np.array([0.0, 5.0, 0.0])
        agent.epsilon = 0.0
        self.assertEqual(agent.act(1), 1)

    def test_actions_are_in_range(self):
        agent = RandomAgent(n_actions=5, seed=3)
        acts = {agent.act(0) for _ in range(200)}
        self.assertEqual(acts, {0, 1, 2, 3, 4})


class TestRuleAgent(unittest.TestCase):
    def test_1d_moves_right_until_goal(self):
        agent = RuleAgent(n_actions=3, goal_state=5)
        self.assertEqual(agent.act(2), 1)
        self.assertEqual(agent.act(5), 0)

    def test_2d_aligns_row_then_column(self):
        agent = RuleAgent(n_actions=5, goal_state=3 * 4 + 3, grid=4)  # 目标在右下角
        self.assertEqual(agent.act(0), 1)   # down
        self.assertEqual(agent.act(12), 3)  # 已在底行 -> right
        self.assertEqual(agent.act(15), 4)  # 到达 -> stay


class TestMetrics(unittest.TestCase):
    def test_convergence_detects_first_window(self):
        s = pd.Series([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(convergence_episode(s, window=3, threshold=1.0), 3)

    def test_convergence_returns_minus_one_when_never_converged(self):
        s = pd.Series([1, 0] * 10)
        self.assertEqual(convergence_episode(s, window=5, threshold=0.9), -1)

    def test_summarize_basic_fields(self):
        df = pd.DataFrame(
            {
                "return": [0.0, 1.0, 1.0, 1.0],
                "steps": [10, 6, 5, 5],
                "success": [0.0, 1.0, 1.0, 1.0],
                "timeout": [1.0, 0.0, 0.0, 0.0],
            }
        )
        out = summarize(df, tail=2, window=2)
        self.assertAlmostEqual(out["success_rate"], 0.75)
        self.assertAlmostEqual(out["success_tail"], 1.0)
        self.assertAlmostEqual(out["steps_tail"], 5.0)


if __name__ == "__main__":
    unittest.main()
