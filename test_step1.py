"""第 1 步本地自测脚本：验证确定性数学验算与智能判题。"""

from math_tools import check_answer, safe_calc


def main():
    print("=== 1. 测试安全计算器 safe_calc ===")
    for expr in ["(12 + 8) × 3", "48 ÷ 6 + 5", "100 - 3 × 15", "__import__('os').system('ls')"]:
        print(f"  输入: {expr:32s} -> {safe_calc(expr)}")

    print("\n=== 2. 测试三年级孩子各种答题姿势（标准答案 = 24） ===")
    cases = [
        "24",
        "24个苹果",
        "3 × 8 = 24",
        "3 × 8 = 26",   # 算式列对了，但乘法算错了！
        "3 × 7 = 21",   # 算式本身没算错，但题意理解错了！
        "（4 + 2）× 4",
        "我不会做",
    ]
    for ans in cases:
        res = check_answer(ans, expected_answer=24)
        flag = "✅ 对" if res["correct"] else "❌ 错"
        print(f"  孩子输入: {ans:14s} -> {flag} | {res['reason']}")


if __name__ == "__main__":
    main()
