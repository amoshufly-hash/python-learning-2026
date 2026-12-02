# python-learning-2026

面向具身智能（Embodied AI）方向的 Python 基础练习仓库：从语法基础到 NumPy / Pandas / 数据可视化，为后续阅读强化学习与机器人仿真代码打基础。

## 项目背景

本仓库记录系统自学 Python 的打卡练习，目标是能够：

- 读懂仿真环境、智能体（Agent）相关的 Python 代码；
- 使用 NumPy 处理状态向量与矩阵运算；
- 使用 Pandas 整理实验数据，用 matplotlib 绘制学习曲线；
- 在 GitHub 上维护可运行的代码作品集。

## 环境要求

- macOS / Linux，Python 3.14
- 依赖：requests、numpy、pandas、matplotlib

## 快速开始

```bash
# 1. 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行任意练习脚本，例如
python3 task_1_9.py
python3 task_1_14.py
python3 task_1_15.py   # 运行后在当前目录生成 curve.png 学习曲线

# 4. 运行整合 Demo
python3 main.py         # 生成 trajectory_demo.txt / result_demo.csv / curve_demo.png
```

## 练习清单

### 1. Python 基础

- `task_1_6.py` 字典（dict）：机器人关节角、末端位置等状态数据的存取与更新。
- `task_1_7.py` 函数：根据到目标距离计算奖励（reward），含类型标注与 `__main__` 入口。
- `task_1_8.py` 类与对象：`Robot` 类，构造函数、实例属性与方法。
- `task_1_9.py` Agent 类：根据观测 `observation` 选择动作，回合结束 `reset`，并把轨迹写入 `trajectory.txt`。
- `task_1_10.py` 异常处理：`safe_divide` 捕获除零与类型错误。

### 2. 网络请求

- `task_1_11.py` 使用 `requests` 调用公开 GET 接口，解析 JSON 响应。

### 3. 数值计算（NumPy）

- `task_1_12.py` 一维向量与二维矩阵：shape、索引、切片、广播。
- `task_1_13.py` 逐元素乘法 `*` 与矩阵乘法 `@`、转置、统计量。

### 4. 数据处理与可视化（Pandas / matplotlib）

- `task_1_14.py` 用 DataFrame 整理 episode / reward / steps，筛选、统计并保存 `result.csv`。
- `task_1_15.py` 绘制奖励随 episode 变化的学习曲线，保存为 `curve.png`。

### 5. 整合 Demo

- `main.py` 完整流程：`Environment` 一维模拟环境 + `Agent` 决策 + 回合循环，逐步记录轨迹、汇总回合数据并绘制回报曲线。当前 Agent 使用写死的阈值规则，尚未从奖励中学习。

## 数据文件

- `trajectory.txt`：Agent 一次回合的观测—动作轨迹记录。
- `result.csv`：5 个 episode 的奖励与步数统计。
- `trajectory_demo.txt` / `result_demo.csv`：`main.py` 一次运行的示例逐步轨迹与回合汇总。

## 技术栈

Python 3 · NumPy · Pandas · matplotlib · requests · Git

## 后续计划

- 在 Demo 基础上接入可学习策略（如 Q-learning），对比规则策略的表现；
- 后续再学习 PyTorch 基础、强化学习算法与仿真环境（MuJoCo 等）。
