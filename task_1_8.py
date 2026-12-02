class Robot:
    def __init__(self, name):      # ① 构造函数，造对象时自动调用
        self.name = name           # ② self.name 是这个对象的属性
        self.step = 0

    def say_hello(self):
        print(f"我是机器人 {self.name}")

    def step_once(self):           # ③ 实例方法，第一个参数永远是 self
        self.step += 1
        print(f"{self.name} 走了第 {self.step} 步")


# ④ 实例化：按模板造出具体对象
r1 = Robot("ur5")
r2 = Robot("fr3")

# ⑤ 用 对象.方法() 调用
r1.say_hello()         # 先让 r1 打招呼
r1.step_once()
r1.step_once()
r2.step_once()
