import requests

# 请求 1：百度首页，验证 GET + 状态码 + 纯文本
resp1 = requests.get("https://www.baidu.com", timeout=10)
print("状态码:", resp1.status_code)
print("网页字符数:", len(resp1.text))

# 请求 2：今日诗词公开接口，返回 JSON 字典
resp2 = requests.get("https://v2.jinrishici.com/one.json", timeout=10)
print("状态码:", resp2.status_code)
data = resp2.json()
print("今日诗句:", data["data"]["content"])
