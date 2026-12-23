"""第 2 步：轻量级小学数学知识库与检索器（Structured RAG）。

设计原则：
1. 自动扫描 knowledge/grade*.json，以后扩展四、五、六年级只需新增 grade4.json 等文件，代码零改动。
2. 支持两种检索：
   - 精准按专题 ID 取卡片（出题时最稳）
   - 按关键词/自然语言打分检索（孩子自由提问或找相似题型时使用）
3. 提供 format_knowledge_for_prompt()，直接拼成干净的上下文片段喂给大模型。
"""

import json
from pathlib import Path
from typing import Any

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"


class MathKnowledgeBase:
    """小学数学课标与母题知识库。"""

    def __init__(self, knowledge_dir: Path = KNOWLEDGE_DIR):
        self.knowledge_dir = knowledge_dir
        self.grades: dict[int, dict[str, Any]] = {}
        self._load_all()

    def _load_all(self) -> None:
        if not self.knowledge_dir.exists():
            return
        for path in sorted(self.knowledge_dir.glob("grade*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            grade = int(data["grade"])
            self.grades[grade] = data

    def list_topics(self, grade: int = 3) -> list[dict[str, Any]]:
        """列出指定年级的全部应用题专题。"""
        grade_data = self.grades.get(grade)
        if not grade_data:
            return []
        return grade_data.get("topics", [])

    def get_global_rules(self, grade: int = 3) -> list[str]:
        """获取该年级的防超纲红线规则。"""
        grade_data = self.grades.get(grade, {})
        return grade_data.get("global_rules", [])

    def get_topic(self, topic_id: str, grade: int = 3) -> dict[str, Any] | None:
        """按专题 ID 精准获取知识卡片。"""
        for topic in self.list_topics(grade):
            if topic["id"] == topic_id:
                return topic
        return None

    def search(self, query: str, grade: int = 3, top_k: int = 2) -> list[dict[str, Any]]:
        """轻量检索：按关键词命中 + 文本匹配给每个专题打分，返回最相关的 top_k 张卡片。"""
        q = query.strip()
        topics = self.list_topics(grade)
        if not q or not topics:
            return topics[:top_k]

        scored: list[tuple[int, dict[str, Any]]] = []
        for topic in topics:
            score = 0
            # 1. 关键词命中权重最高
            for kw in topic.get("keywords", []):
                if kw in q:
                    score += 3
            # 2. 专题名、解题思路、易错点、母题中出现查询词
            blob = (
                topic.get("topic_name", "")
                + topic.get("solving_pattern", "")
                + "".join(topic.get("common_traps", []))
                + topic.get("seed_problem", {}).get("question", "")
            )
            for ch in set(q):
                if ch.strip() and ch in blob:
                    score += 1
            scored.append((score, topic))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [t for _, t in scored[:top_k]]

    def format_for_prompt(self, topic: dict[str, Any], grade: int = 3) -> str:
        """把防超纲规则 + 专题母题卡片格式化为可直接注入 LLM 上下文的文本。"""
        rules = "\n".join(f"- {r}" for r in self.get_global_rules(grade))
        traps = "\n".join(f"- {t}" for t in topic.get("common_traps", []))
        seed = topic.get("seed_problem", {})
        return (
            f"【{grade}年级防超纲红线】\n{rules}\n\n"
            f"【当前专题知识卡片】{topic['topic_name']}（难度 {topic['difficulty']}/3）\n"
            f"- 核心解题套路：{topic['solving_pattern']}\n"
            f"- 画图指导：{topic['diagram_guide']}\n"
            f"- 三年级常见易错坑：\n{traps}\n"
            f"- 经典母题参考：{seed.get('question', '')}\n"
            f"  参考算式：{seed.get('expr', '')} = {seed.get('answer', '')}"
        )
