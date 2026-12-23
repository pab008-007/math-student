"""第 3 步试玩脚本：在终端完整体验一次 LangGraph 出题验算 + 魔法求助 + 分级引导！

用法：
  1. 自动演示模式（不需手动输入，快速验证全链路）：
     python3 test_step3.py --demo
  2. 亲自试玩模式（像孩子一样答题、输入 h 划重点、s 拆一步、q 退出）：
     python3 test_step3.py
"""

import sys
from agent import problem_generator_graph, tutor_graph


def run_demo():
    print("🚀 [自动演示] 启动 LangGraph 出题 + Python 验算闭环（主题：恐龙探险岛，专题：倍数问题）...")
    gen_out = problem_generator_graph.invoke(
        {"grade": 3, "topic_id": "multiple", "theme": "dinosaur"}
    )
    problem = gen_out["problem"]
    print(f"\n✅ 出题成功！（尝试次数={gen_out['attempts']}，Python验算通过={gen_out['verify_ok']}）")
    print(f"📌 关卡：{problem['title']}")
    print(f"📖 题目：{problem['question']}")
    print(f"🔒 [后台隐藏答案] {problem['expr']} = {problem['answer']}{problem.get('unit', '')}")

    print("\n--- 模拟动作 1：孩子点 🔍 划重点 ---")
    r1 = tutor_graph.invoke({"problem": problem, "action": "highlight", "wrong_count": 0})
    print("🤖", r1["reply"])

    print("\n--- 模拟动作 2：孩子第一次答错（随便猜了个 999） ---")
    r2 = tutor_graph.invoke(
        {"problem": problem, "action": "submit", "user_input": "999", "wrong_count": 0}
    )
    print("🤖", r2["reply"])

    print("\n--- 模拟动作 3：孩子答对了！ ---")
    r3 = tutor_graph.invoke(
        {
            "problem": problem,
            "action": "submit",
            "user_input": str(problem["answer"]),
            "wrong_count": r2.get("wrong_count", 1),
        }
    )
    print("🤖", r3["reply"])
    print("🎉 通关状态 solved =", r3["solved"])


def run_interactive():
    print("🦖 欢迎来到【数学小侦探】终端试玩版！")
    gen_out = problem_generator_graph.invoke(
        {"grade": 3, "topic_id": "multiple", "theme": "dinosaur"}
    )
    problem = gen_out["problem"]
    print(f"\n📌 {problem['title']}")
    print(f"📖 {problem['question']}")
    print("（输入答案数字/算式，或输入 h=划重点 / s=拆一步 / ?问题=提问 / q=退出）\n")

    wrong_count = 0
    while True:
        user = input("👦 你的回答 > ").strip()
        if not user or user.lower() == "q":
            print("👋 下次再见！")
            break
        if user.lower() == "h":
            out = tutor_graph.invoke({"problem": problem, "action": "highlight", "wrong_count": wrong_count})
        elif user.lower() == "s":
            out = tutor_graph.invoke({"problem": problem, "action": "split", "wrong_count": wrong_count})
        elif user.startswith("?") or user.startswith("？"):
            out = tutor_graph.invoke(
                {"problem": problem, "action": "chat", "user_input": user[1:], "wrong_count": wrong_count}
            )
        else:
            out = tutor_graph.invoke(
                {"problem": problem, "action": "submit", "user_input": user, "wrong_count": wrong_count}
            )
            wrong_count = out.get("wrong_count", wrong_count)

        print(f"🤖 {out['reply']}\n")
        if out.get("solved") or out.get("reveal_solution"):
            print("✨ 本关结束！")
            break


if __name__ == "__main__":
    if "--demo" in sys.argv:
        run_demo()
    else:
        run_interactive()
