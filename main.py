"""
main.py  整合练习：一维环境 + Agent + 轨迹记录 + 奖励统计 + 学习曲线
运行: python3 main.py
输出: trajectory_demo.txt / result_demo.csv / curve_demo.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class Environment:
    """一维模拟环境：状态 x 表示离目标的位置，范围 [0, 1]"""

    def __init__(self, goal=0.8):
        self.goal = goal
        self.x = 0.0

    def reset(self):
        """每个回合开始时，随机给一个初始位置"""
        self.x = np.random.uniform(0, 1)
        return {"x": round(self.x, 2)}

    def step(self, action):
        """接收动作，返回 (下一观测, 奖励, 是否结束)"""
        if action == "move_forward":
            self.x += 0.15
        else:
            self.x -= 0.05
        # 限制在 [0, 1] 范围内
        self.x = min(max(self.x, 0.0), 1.0)
        # 奖励：离目标越近越高
        reward = 1.0 - abs(self.x - self.goal)
        done = self.x >= self.goal
        next_obs = {"x": round(self.x, 2)}
        return next_obs, round(reward, 2), done


class Agent:
    """根据观测 x 选择动作的智能体"""

    def __init__(self, name):
        self.name = name
        self.step_count = 0

    def act(self, observation):
        self.step_count += 1
        if observation["x"] > 0.5:
            return "move_forward"
        return "wait"

    def reset(self):
        self.step_count = 0


def main():
    env = Environment(goal=0.8)
    agent = Agent("ur5")

    episodes = 5
    records = []   # 存每一步的轨迹文本
    rows = []       # 存每个回合的汇总数据

    for ep in range(1, episodes + 1):
        obs = env.reset()
        agent.reset()
        total_reward = 0.0

        # 一个回合内部循环：选动作 → 环境反馈，直到结束或步数上限
        while True:
            action = agent.act(obs)
            next_obs, reward, done = env.step(action)
            total_reward += reward
            records.append(
                f"episode {ep} 观测 {obs} → 动作 {action}，步数 {agent.step_count}"
            )
            obs = next_obs
            if done or agent.step_count >= 20:
                break

        rows.append({
            "episode": ep,
            "reward": round(total_reward, 2),
            "steps": agent.step_count,
        })
        print(f"第 {ep} 回合：总奖励 {total_reward:.2f}，步数 {agent.step_count}")

    # 1. 轨迹写入文本文件
    with open("trajectory_demo.txt", "w", encoding="utf-8") as f:
        for line in records:
            f.write(line + "\n")

    # 2. 汇总数据存 CSV
    df = pd.DataFrame(rows)
    df.to_csv("result_demo.csv", index=False)
    print("\n平均奖励:", round(df["reward"].mean(), 2))
    print("最大步数:", df["steps"].max())

    # 3. 画学习曲线
    plt.plot(df["episode"], df["reward"], marker="o")
    plt.xlabel("episode")
    plt.ylabel("reward")
    plt.title("Learning Curve (Demo)")
    plt.savefig("curve_demo.png", dpi=150)
    print("\n已生成 trajectory_demo.txt / result_demo.csv / curve_demo.png")


if __name__ == "__main__":
    main()
