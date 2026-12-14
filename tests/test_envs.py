"""环境的不变量测试：边界、终止、奖励分解、随机性可复现。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rlreach.envs import Grid2D, Reach1D, RewardConfig  # noqa: E402


class TestReach1D(unittest.TestCase):
    def setUp(self):
        self.env = Reach1D(n=6, seed=0)

    def test_move_right_increases_position(self):
        self.env.pos = 2
        obs, _, _, _ = self.env.step(1)
        self.assertEqual(obs, 3)

    def test_cannot_leave_left_boundary(self):
        self.env.pos = 0
        obs, _, _, _ = self.env.step(2)
        self.assertEqual(obs, 0)

    def test_cannot_overshoot_goal(self):
        self.env.pos = self.env.goal
        obs, _, _, _ = self.env.step(1)
        self.assertEqual(obs, self.env.goal)

    def test_reaching_goal_terminates_with_bonus(self):
        self.env.pos = self.env.goal - 1
        _, reward, done, info = self.env.step(1)
        self.assertTrue(done)
        self.assertEqual(info["bonus"], self.env.cfg.bonus)
        self.assertAlmostEqual(reward, info["tracking"] + info["step_cost"] + info["bonus"], places=4)

    def test_timeout_terminates_episode(self):
        cfg = RewardConfig(max_steps=3)
        env = Reach1D(n=6, cfg=cfg, seed=0)
        env.reset()
        done = False
        info = {}
        for _ in range(3):
            _, _, done, info = env.step(0)  # 原地等待，不可能到达
        self.assertTrue(done)
        self.assertEqual(info["timeout"], 1.0)
        self.assertEqual(info["bonus"], 0.0)

    def test_reward_decomposition_matches_total(self):
        cfg = RewardConfig(w_tracking=0.1, step_cost=0.01, bonus=1.0)
        env = Reach1D(n=5, cfg=cfg, seed=1)
        env.reset()
        _, reward, _, info = env.step(2)
        self.assertAlmostEqual(reward, info["tracking"] + info["step_cost"] + info["bonus"], places=4)

    def test_seed_reproducibility(self):
        a, b = Reach1D(n=8, seed=42), Reach1D(n=8, seed=42)
        self.assertEqual(a.reset(), b.reset())

    def test_illegal_action_raises(self):
        self.env.reset()
        with self.assertRaises(ValueError):
            self.env.step(7)


class TestGrid2D(unittest.TestCase):
    def setUp(self):
        self.env = Grid2D(size=4, seed=0)

    def test_state_index_is_row_major(self):
        self.env.row, self.env.col = 2, 3
        self.assertEqual(self.env._obs(), 2 * 4 + 3)

    def test_wall_blocks_movement(self):
        self.env.row, self.env.col = 0, 0
        obs, _, _, _ = self.env.step(0)  # up 越界
        self.assertEqual(obs, 0)

    def test_goal_terminates(self):
        self.env.row, self.env.col = self.env.size - 1, self.env.size - 2
        _, _, done, info = self.env.step(3)  # right 到目标
        self.assertTrue(done)
        self.assertEqual(info["bonus"], self.env.cfg.bonus)

    def test_render_shape(self):
        self.env.reset()
        lines = self.env.render().splitlines()
        self.assertEqual(len(lines), self.env.size)
        self.assertEqual(len(lines[0]), self.env.size)


if __name__ == "__main__":
    unittest.main()
