import pandas as pd

# 1. 用字典建表：键=列名，值=这一列的数据
df = pd.DataFrame({
    "episode": [1, 2, 3, 4, 5],
    "reward":  [0.2, 0.5, 0.9, 0.7, 1.2],
    "steps":   [100, 120, 95, 110, 105]
})

# 2. 筛选：reward 大于 0.5 的行
good = df[df["reward"] > 0.5]

print("整张表：")
print(df)

print("\n奖励大于 0.5 的行：")
print(good)

# 3. 统计
print("\n平均奖励:", df["reward"].mean())   # 平均奖励
print("最大步数:", df["steps"].max())     # 最大步数

# 4. 存 CSV / 读回 CSV
df.to_csv("result.csv", index=False)
df2 = pd.read_csv("result.csv")
print("\n读回的 CSV:")
print(df2)