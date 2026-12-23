"""第 2 步本地自测脚本：验证三年级知识库加载、检索与 Prompt 注入格式。"""

from retriever import MathKnowledgeBase


def main():
    kb = MathKnowledgeBase()

    print("=== 1. 当前已加载的三年级应用题专题 ===")
    for t in kb.list_topics(grade=3):
        print(f"  [{t['id']:13s}] 难度★{t['difficulty']} | {t['topic_name']}")

    print("\n=== 2. 模拟轻量 RAG 检索 ===")
    queries = [
        "孩子总是搞不清几倍多几怎么画线段图",
        "围萝卜地篱笆一面靠墙怎么算",
        "照这样计算买5盘饼干要多少钱",
    ]
    for q in queries:
        hits = kb.search(q, grade=3, top_k=1)
        top = hits[0]
        print(f"  查询: {q}")
        print(f"  -> 命中专题: {top['topic_name']} (id={top['id']})")

    print("\n=== 3. 预览即将注入给大模型的上下文（以“倍数问题”为例） ===")
    card = kb.get_topic("multiple", grade=3)
    print(kb.format_for_prompt(card, grade=3))


if __name__ == "__main__":
    main()
