import pandas as pd
import matplotlib.pyplot as plt

df = pd.DataFrame({
    "episode": [1, 2, 3, 4, 5],
    "reward":  [0.2, 0.5, 0.9, 0.7, 1.2],
    "steps":   [100, 120, 95, 110, 105]
})

plt.plot(df["episode"], df["reward"], marker="o")
plt.xlabel("episode")
plt.ylabel("reward")
plt.title("Learning Curve")
plt.savefig("curve.png", dpi=150)
print("图片已保存: curve.png")
