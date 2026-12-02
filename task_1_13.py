import numpy as np

a = np.array([1, 2, 3])

# * 是逐元素相乘：每个位置各乘各的
print(a * a)

# @ 是矩阵乘法：线性代数里的矩阵 × 向量
W = np.array([[2, 0], [0, 3]])   # 2×2 矩阵
v = np.array([0.5, 0.8])          # 2 维向量
out = W @ v                       # 矩阵乘法
print(out)

print(W.T)                        # 转置：行列互换

print(np.mean(v), np.sum(v), np.max(v))
