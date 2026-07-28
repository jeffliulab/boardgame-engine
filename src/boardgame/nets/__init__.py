"""神经网络层：S2 第3章起，用学出来的判断代替随机模拟。

⚠️ 这一层是唯一需要 GPU 的部分。S1 全部、S2 第 0–2 章全部都只用 Python 标准库。
安装：`pip install -e ".[nn]"`；RTX 50 系（Blackwell / sm_120）需要 cu128 轮子，
见 README。
"""
