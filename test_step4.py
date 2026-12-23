"""第 4 步本地自测脚本：验证 SQLite 错题本、成长星星与自适应“复仇出题”推荐。"""

from pathlib import Path
from memory import LearningMemory


def main():
    tmp_db = Path(__file__).resolve().parent / "_test_step4.db"
    if tmp_db.exists():
        tmp_db.unlink()

    mem = LearningMemory(db_path=tmp_db)

    print("=== 1. 模拟孩子做了 2 道题 ===")
    # 第 1 题：两步乘加，一次就答对了！
    r1 = mem.record_result(
        grade=3,
        problem={"topic_id": "two_step_mix", "title": "太空果汁找零", "question": "50元买4瓶8元果汁剩多少？", "expr": "50-4*8", "answer": 18, "unit": "元"},
        solved=True,
        wrong_count=0,
    )
    print(f"  第 1 题（一次做对）-> 获得 ⭐{r1['earned_stars']}，当前：{r1['profile']}")

    # 第 2 题：倍数问题，卡壳错了 2 次才做对
    r2 = mem.record_result(
        grade=3,
        problem={"topic_id": "multiple", "title": "恐龙蛋大发现", "question": "三角龙6只，霸王龙是3倍多2只，霸王龙几只？", "expr": "6*3+2", "answer": 20, "unit": "只"},
        solved=True,
        wrong_count=2,
        wrong_inputs=["18", "11"],
        diagnosis="算完 6×3=18 后忘记加多出的 2 只",
    )
    print(f"  第 2 题（错2次后做对）-> 获得 ⭐{r2['earned_stars']}，记入错题本={r2['mistake_logged']}")

    print("\n=== 2. 看看系统如何“自学习”推荐下一题 ===")
    rec = mem.pick_next_recommendation(grade=3)
    print(f"  推荐模式: {rec['mode']}")
    print(f"  推荐理由: {rec['reason']}")
    print(f"  将注入大模型的 weakness_note:\n    {rec['weakness_note']}")

    print("\n=== 3. 模拟孩子在“复仇变式题”里一次做对！ ===")
    r3 = mem.record_result(
        grade=3,
        problem={"topic_id": "multiple", "title": "魔法糖果倍增", "question": "红糖5颗，蓝糖是红糖4倍多3颗，蓝糖几颗？", "expr": "5*4+3", "answer": 23, "unit": "颗"},
        solved=True,
        wrong_count=0,
        revenge_mistake_id=rec["revenge_mistake_id"],
    )
    print(f"  复仇成功！旧错题已攻克={r3['revenge_cleared']}，最新档案={r3['profile']}")

    print("\n=== 4. 预览「家长悄悄看」报告摘要 ===")
    report = mem.get_parent_report(grade=3)
    for t in report["topics"]:
        if t["attempts"] > 0:
            print(f"  - {t['topic_name']}: 掌握度 {t['mastery_score']}% (做过{t['attempts']}次，错{t['total_wrong']}次)")
    print(f"  - 错题本记录数: {len(report['mistakes'])}（已攻克={report['mistakes'][0]['mastered']}）")

    tmp_db.unlink()


if __name__ == "__main__":
    main()
