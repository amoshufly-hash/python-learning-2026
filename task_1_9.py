class Agent:
    def __init__(self, name):
        self.name = name
        self.step_count = 0         # 记录当前 episode 走了几步

    def act(self, observation):
        """根据观测决定动作， 返回动作字符串"""
        self.step_count += 1
        if observation["x"] > 0.5:
            action = "move_forward"
        else:
            action = "wait"
        return action

    def reset(self):
        """回合结束， 步数清零"""
        self.step_count = 0
        print(f"{self.name} 已重置")


agent = Agent("ur5")

# 模拟环境给的一串观测（每个观测是一个字典）
obs_list = [{"x": 0.2}, {"x": 0.8}, {"x": 0.6}]

records = []          # ① 先建空列表

for obs in obs_list:     # ② 循环里收集记录
    action = agent.act(obs)
    print(f"观测 {obs} → 动作 {action}， 步数 {agent.step_count}")
    records.append(f"观测 {obs} → 动作 {action}，步数 {agent.step_count}")

agent.reset()
print("重置后步数：", agent.step_count)

# ③ 循环结束后，把 records 写入文件
with open("trajectory.txt", "w", encoding="utf-8") as f:
    for line in records:
        f.write(line + "\n")

# ④ 读回来验证
with open("trajectory.txt", "r", encoding="utf-8") as f:
    content = f.read()
print("--- 文件内容 ---")
print(content)