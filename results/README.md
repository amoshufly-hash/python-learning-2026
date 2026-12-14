# results 目录说明

| 文件 | 内容 | 生成方式 |
|---|---|---|
| `benchmark_table.csv` | 3 环境 × 3 智能体的跨种子汇总（均值/标准差） | `python experiments/benchmark.py` |
| `ablation_table.csv` | 奖励塑形 × 探索调度的跨种子汇总 | `python experiments/ablation.py` |
| `fig_learning_curves.svg` | 三环境成功率学习曲线（20 回合滑动平均） | `python analysis/make_figures.py` |
| `fig_ablation.svg` | 消融：达成 90% 成功所需回合 | 同上 |

逐回合原始数据（`benchmark_runs.csv`、`ablation_runs.csv`，共约 2 MB）不入库，由上述脚本按相同 seed 完整重建；`benchmark_summary_raw.csv`、`ablation_summary_raw.csv`（每个种子一行）同样可重新生成。

图为 SVG（文本格式，可直接在浏览器打开），体积经坐标精度压缩，不影响渲染。
