# #  定义字典
# sample = {
#     "obs": [0.1, 0.2],
#     "action": [0.5],
#     "reward": 1.0
# }
# #  读取
# print(sample["obs"])
# #  新增/修改字段
# sample["next_obs"] = [0.15, 0.25]
# print(sample)
# 定义字典
robot_data = {
    "joint_angle": [0.0, 0.5, 1.0],
    "end_pos": [0.2, 0.3, 0.1],
    "done": False
}
# 打印整个字典和打印末端坐标
print(robot_data)
print(robot_data["end_pos"])
# 新增reward，再打印一次更新后的字典
robot_data["reward"] = 0.75
print(robot_data)