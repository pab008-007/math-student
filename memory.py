"""第 4 步：SQLite 错题本、成长档案与“自学习”薄弱点推荐（对应第 5 章长期记忆）。

核心能力：
1. 成长激励：记录星星、连击（Combo）、等级称号（让孩子越玩越有成就感）。
2. 错题本与归因：孩子卡壳时自动记录原题、错误输入与卡壳原因，支持“攻克标记”。
3. 自适应出题（自学习自进步）：
   pick_next_recommendation() 自动找出掌握度最低/有未攻克错题的专题，
   提炼出 weakness_note 喂给第 3 步的 problem_generator_graph，重点攻克薄弱环节！
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from retriever import MathKnowledgeBase

DEFAULT_DB = Path(__file__).resolve().parent / "math_adventure.db"

BADGES = [
    (0, "🌱 数学小萌新"),
    (10, "🔍 线索小侦探"),
    (25, "🧭 冒险岛向导"),
    (50, "⚡ 算术大队长"),
    (100, "👑 数学小传奇"),
]


def _calc_badge(stars: int) -> str:
    title = BADGES[0][1]
    for threshold, name in BADGES:
        if stars >= threshold:
            title = name
    return title


class LearningMemory:
    """孩子的长期学情记忆与错题本（基于 SQLite）。"""

    def __init__(self, db_path: Path = DEFAULT_DB):
        self.db_path = Path(db_path)
        self.kb = MathKnowledgeBase()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS player_profile (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    stars INTEGER NOT NULL DEFAULT 0,
                    streak INTEGER NOT NULL DEFAULT 0,
                    best_streak INTEGER NOT NULL DEFAULT 0,
                    total_solved INTEGER NOT NULL DEFAULT 0
                );

                INSERT OR IGNORE INTO player_profile (id, stars, streak, best_streak, total_solved)
                VALUES (1, 0, 0, 0, 0);

                CREATE TABLE IF NOT EXISTS topic_stats (
                    grade INTEGER NOT NULL,
                    topic_id TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    solved_first_try INTEGER NOT NULL DEFAULT 0,
                    total_wrong INTEGER NOT NULL DEFAULT 0,
                    mastery_score INTEGER NOT NULL DEFAULT 50,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (grade, topic_id)
                );

                CREATE TABLE IF NOT EXISTS mistakes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    grade INTEGER NOT NULL,
                    topic_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    question TEXT NOT NULL,
                    expr TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    unit TEXT NOT NULL DEFAULT '',
                    wrong_inputs TEXT NOT NULL DEFAULT '[]',
                    diagnosis TEXT NOT NULL DEFAULT '',
                    mastered INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def get_profile(self) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM player_profile WHERE id = 1").fetchone()
            stars = row["stars"]
            return {
                "stars": stars,
                "streak": row["streak"],
                "best_streak": row["best_streak"],
                "total_solved": row["total_solved"],
                "badge": _calc_badge(stars),
            }

    def record_result(
        self,
        grade: int,
        problem: dict[str, Any],
        solved: bool,
        wrong_count: int,
        wrong_inputs: list[str] | None = None,
        diagnosis: str = "",
        revenge_mistake_id: int | None = None,
    ) -> dict[str, Any]:
        """记录一次做题结果：更新星星、连击、专题掌握度与错题本。"""
        topic_id = problem.get("topic_id", "multiple")
        wrong_inputs = wrong_inputs or []
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 1. 奖励星星（答错后努力学完也有 1 颗鼓励星，保护孩子自信！）
        if solved and wrong_count == 0:
            earned_stars = 3
        elif solved:
            earned_stars = 2
        else:
            earned_stars = 1

        with self._conn() as conn:
            prof = conn.execute("SELECT * FROM player_profile WHERE id = 1").fetchone()
            new_stars = prof["stars"] + earned_stars
            new_streak = (prof["streak"] + 1) if solved else 0
            new_best = max(prof["best_streak"], new_streak)
            new_solved = prof["total_solved"] + (1 if solved else 0)
            conn.execute(
                """
                UPDATE player_profile
                SET stars = ?, streak = ?, best_streak = ?, total_solved = ?
                WHERE id = 1
                """,
                (new_stars, new_streak, new_best, new_solved),
            )

            # 2. 更新该专题掌握度
            row = conn.execute(
                "SELECT * FROM topic_stats WHERE grade = ? AND topic_id = ?",
                (grade, topic_id),
            ).fetchone()
            if row:
                attempts = row["attempts"] + 1
                first_try = row["solved_first_try"] + (1 if (solved and wrong_count == 0) else 0)
                total_wrong = row["total_wrong"] + wrong_count
                score = row["mastery_score"]
            else:
                attempts = 1
                first_try = 1 if (solved and wrong_count == 0) else 0
                total_wrong = wrong_count
                score = 50

            # 动态调整掌握度（0~100）
            if solved and wrong_count == 0:
                score = min(100, score + 15)
            elif solved:
                score = min(100, score + 5)
            else:
                score = max(10, score - 15)

            conn.execute(
                """
                INSERT INTO topic_stats (grade, topic_id, attempts, solved_first_try, total_wrong, mastery_score, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(grade, topic_id) DO UPDATE SET
                    attempts = excluded.attempts,
                    solved_first_try = excluded.solved_first_try,
                    total_wrong = excluded.total_wrong,
                    mastery_score = excluded.mastery_score,
                    updated_at = excluded.updated_at
                """,
                (grade, topic_id, attempts, first_try, total_wrong, score, now),
            )

            # 3. 只要有卡壳（答错 >= 1 次），就记入错题本并自动归因
            mistake_logged = False
            if wrong_count > 0 or not solved:
                diag = diagnosis or (
                    "中途卡壳超过2次，需要强化数量关系与分步拆解"
                    if wrong_count >= 2
                    else "首次作答有偏差，建议下次用变式题巩固"
                )
                conn.execute(
                    """
                    INSERT INTO mistakes (grade, topic_id, title, question, expr, answer, unit, wrong_inputs, diagnosis, mastered, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        grade,
                        topic_id,
                        str(problem.get("title", "应用题挑战")),
                        str(problem.get("question", "")),
                        str(problem.get("expr", "")),
                        str(problem.get("answer", "")),
                        str(problem.get("unit", "")),
                        json.dumps(wrong_inputs, ensure_ascii=False),
                        diag,
                        now,
                    ),
                )
                mistake_logged = True

            # 4. 如果这是一道“复仇变式题”且孩子一次做对，标记旧错题为已攻克！
            revenge_cleared = False
            if revenge_mistake_id and solved and wrong_count == 0:
                conn.execute(
                    "UPDATE mistakes SET mastered = 1 WHERE id = ?",
                    (revenge_mistake_id,),
                )
                revenge_cleared = True

        return {
            "earned_stars": earned_stars,
            "profile": self.get_profile(),
            "mistake_logged": mistake_logged,
            "revenge_cleared": revenge_cleared,
        }

    def pick_next_recommendation(self, grade: int = 3) -> dict[str, Any]:
        """智能推荐下一题：优先挑未攻克错题或掌握度最低的专题，并自动生成 weakness_note。"""
        topics = self.kb.list_topics(grade=grade)
        topic_map = {t["id"]: t["topic_name"] for t in topics}

        with self._conn() as conn:
            # 优先查最近未攻克的错题（复仇挑战！）
            unmastered = conn.execute(
                """
                SELECT * FROM mistakes
                WHERE grade = ? AND mastered = 0
                ORDER BY id DESC LIMIT 1
                """,
                (grade,),
            ).fetchone()

            if unmastered:
                tid = unmastered["topic_id"]
                tname = topic_map.get(tid, tid)
                wrong_list = json.loads(unmastered["wrong_inputs"] or "[]")
                note = (
                    f"【错题复仇模式】孩子之前在「{tname}」卡住了："
                    f"原题是“{unmastered['question']}”，她曾输入 {wrong_list}，"
                    f"归因：{unmastered['diagnosis']}。"
                    f"请换一个新故事和新数字，出一道结构相似、难度友善的变式题帮她真正攻克！"
                )
                return {
                    "mode": "revenge",
                    "topic_id": tid,
                    "topic_name": tname,
                    "revenge_mistake_id": unmastered["id"],
                    "weakness_note": note,
                    "reason": f"发现未攻克的「{tname}」错题，来一场变式复仇战！",
                }

            # 如果没有未攻克错题，挑掌握度最低（或还没练过）的专题
            rows = conn.execute(
                "SELECT topic_id, mastery_score, attempts FROM topic_stats WHERE grade = ?",
                (grade,),
            ).fetchall()
            stats = {r["topic_id"]: dict(r) for r in rows}

        # 没练过的默认掌握度 50，按掌握度从低到高排
        ranked = sorted(
            topics,
            key=lambda t: (stats.get(t["id"], {}).get("mastery_score", 50), stats.get(t["id"], {}).get("attempts", 0)),
        )
        chosen = ranked[0]
        score = stats.get(chosen["id"], {}).get("mastery_score", 50)
        return {
            "mode": "adaptive",
            "topic_id": chosen["id"],
            "topic_name": chosen["topic_name"],
            "revenge_mistake_id": None,
            "weakness_note": f"该专题当前掌握度 {score}%，请出一道清晰有趣的巩固题。",
            "reason": f"推荐练习「{chosen['topic_name']}」（当前掌握度 {score}%）",
        }

    def get_parent_report(self, grade: int = 3) -> dict[str, Any]:
        """生成「家长悄悄看」学情报告：成长档案 + 各专题掌握度 + 最近错题本。"""
        topics = self.kb.list_topics(grade=grade)
        with self._conn() as conn:
            stat_rows = conn.execute(
                "SELECT * FROM topic_stats WHERE grade = ?", (grade,)
            ).fetchall()
            stats_by_id = {r["topic_id"]: dict(r) for r in stat_rows}

            mistake_rows = conn.execute(
                """
                SELECT * FROM mistakes
                WHERE grade = ?
                ORDER BY id DESC LIMIT 20
                """,
                (grade,),
            ).fetchall()

        topic_summary = []
        for t in topics:
            st = stats_by_id.get(t["id"], {})
            topic_summary.append(
                {
                    "topic_id": t["id"],
                    "topic_name": t["topic_name"],
                    "attempts": st.get("attempts", 0),
                    "solved_first_try": st.get("solved_first_try", 0),
                    "total_wrong": st.get("total_wrong", 0),
                    "mastery_score": st.get("mastery_score", 50),
                }
            )

        mistakes = []
        for m in mistake_rows:
            mistakes.append(
                {
                    "id": m["id"],
                    "topic_id": m["topic_id"],
                    "title": m["title"],
                    "question": m["question"],
                    "expr": m["expr"],
                    "answer": f"{m['answer']}{m['unit']}",
                    "wrong_inputs": json.loads(m["wrong_inputs"] or "[]"),
                    "diagnosis": m["diagnosis"],
                    "mastered": bool(m["mastered"]),
                    "created_at": m["created_at"],
                }
            )

        weakest = sorted(topic_summary, key=lambda x: x["mastery_score"])[:2]
        return {
            "profile": self.get_profile(),
            "topics": topic_summary,
            "mistakes": mistakes,
            "weakest_topics": [w["topic_name"] for w in weakest],
            "next_recommendation": self.pick_next_recommendation(grade=grade),
        }
