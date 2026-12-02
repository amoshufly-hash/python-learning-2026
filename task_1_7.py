def get_reward(dist):
    if dist < 0.1:
        reward = 1.0
    elif dist < 0.5:
        reward = 0.3
    else:
        reward = -0.1
    return reward

for dist in [0.05, 0.3, 0.8]:
    reward = get_reward(dist)
    print(f"距离{dist}, 奖励{reward}")

def get_reward(dist: float) -> float:
    """
    根据距离计算奖励
    :param dist: 到目标的距离
    :return: reward 奖励值
    """
    if dist < 0.1:
        return 1.0
    elif dist < 0.5:
        return 0.3
    else:
        return -0.1

if __name__ == "__main__":
    test_dists = [0.05, 0.3, 0.8]
    for d in test_dists:
        print(f"距离{d}, 奖励{get_reward(d)}")
