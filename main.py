"""肉眼检查脚本：训练一个表格 Q-learning，然后把“训练前 vs 训练后”的一回合走给你看。

运行：python main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rlreach import TabularQAgent, make_env, run_episodes  # noqa: E402
from rlreach.agents import QConfig  # noqa: E402


def rollout(env, agent, max_frames: int = 12) -> None:
    """走一回合并把中间状态打印出来。"""
    agent.reset()
    obs = env.reset()
    print(f"  起点：{env.render().splitlines()[-1] if env.n_actions == 5 else env.render()}")
    steps, total = 0, 0.0
    done = False
    info = {"dist": 0.0, "bonus": 0.0}
    while not done:
        action = agent.act(obs, explore=False)
        obs, reward, done, info = env.step(action)
        steps += 1
        total += reward
        if steps <= max_frames or done:
            name = env.action_names[action]
            print(f"  第 {steps:2d} 步 {name:5s} -> 距离 {int(info['dist']):2d}  奖励 {reward:+.3f}")
    print(f"  共 {steps} 步，累计奖励 {total:.3f}，成功={info['bonus'] > 0}\n")


def main() -> None:
    env = make_env("grid2d", seed=0)
    agent = TabularQAgent(env.n_states, env.n_actions, cfg=QConfig(seed=0), total_episodes=200)

    print("=== 训练前（Q 表全零，等价随机）===")
    rollout(env, agent)

    print("=== 训练 200 回合 ===")
    df = run_episodes(env, agent, 200)
    tail = df.tail(50)
    print(f"  后 50 回合成功率 {tail['success'].mean():.2f}，平均步数 {tail['steps'].mean():.1f}\n")

    print("=== 训练后（贪心，不再探索）===")
    rollout(env, agent)

    print("学到的贪心策略（每格箭头指向动作）：")
    arrows = {0: "↑", 1: "↓", 2: "←", 3: "→", 4: "·"}
    policy = agent.greedy_policy
    for r in range(env.size):
        row = "".join(arrows[int(policy[r * env.size + c])] for c in range(env.size))
        print("  " + row)
    print("  （目标格与训练中很少到达的格子，其贪心动作没有意义，可忽略）")


if __name__ == "__main__":
    main()
