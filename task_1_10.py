def safe_divide(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return "错误：除数不能为 0"
    except TypeError:
        return "错误：类型不对，不能相除"


print(safe_divide(10, 2))
print(safe_divide(10, 0))
print(safe_divide(10, "a"))
