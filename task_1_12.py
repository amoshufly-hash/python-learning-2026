import numpy as np

a = np.array([1.0, 2.0, 3.0])      # 一维数组（向量）
b = np.array([[1, 2, 3], [4, 5, 6]])  # 二维数组（矩阵）

print(a.shape)      # (3,) 看维度
print(b.shape)      # (2, 3) 2行3列
print(a[0])         # 索引取值，下标从 0 开始
print(a[1:3])       # 切片 [2. 3.]
print(a + 10)       # 广播：每个元素都加 10
print(a * 2)        # 每个元素乘 2

state = np.array([0.1, 0.5, -0.2])      # 一维数组（向量）

print(state.shape)      # (3,) 看维度
print(np.sum(state))      # 0.4
print(np.max(state))         # 索引取值，下标从 0 开始
print(state[1:3])       # 切片 [0.5 -0.2]
print(state + 0.1)       # 广播：每个元素都加 0.1
print(state * 2)        # 每个元素乘 2
