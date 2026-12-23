"""第 5 步：FastAPI 后端服务，把 LangGraph 状态图 + SQLite 记忆包装成网页接口。

启动方式：
  python3 server.py
然后浏览器打开：
  http://127.0.0.1:8000
"""

from concurrent.futures import Future, ThreadPoolExecutor
import threading
import uuid
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import THEMES, problem_generator_graph, tutor_graph
from memory import LearningMemory
from retriever import MathKnowledgeBase

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="数学小侦探 · 冒险岛", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

kb = MathKnowledgeBase()
memory = LearningMemory()

# 内存保存当前进行中的题目会话（隐藏标准答案，防止前端直接看到）
SESSIONS: dict[str, dict[str, Any]] = {}
RECENT_EXPRS: list[str] = []  # 记录最近 8 道题的算式，防重复出题

# 后台预生成池：孩子看页面/做当前题时，后台悄悄把下一道题生成并验算好，实现点“开始新冒险”秒出！
_PREFETCH_POOL = ThreadPoolExecutor(max_workers=2)
_PREFETCH_LOCK = threading.Lock()
_PREFETCH_FUTURES: dict[tuple[int, str, str], Future] = {}


def _generate_bundle(grade: int, theme: str, topic_id: str) -> dict[str, Any]:
    """实际执行推荐 + LangGraph 出题 + Python 验算。"""
    theme = theme if theme in THEMES else "dinosaur"
    mode = "manual"
    revenge_mistake_id = None
    weakness_note = ""
    reason = ""

    if topic_id == "auto":
        rec = memory.pick_next_recommendation(grade=grade)
        real_topic_id = rec["topic_id"]
        mode = rec["mode"]
        revenge_mistake_id = rec["revenge_mistake_id"]
        weakness_note = rec["weakness_note"]
        reason = rec["reason"]
    else:
        real_topic_id = topic_id
        card = kb.get_topic(topic_id, grade=grade)
        reason = f"自选挑战：{card['topic_name']}" if card else "开始新冒险！"

    gen_out = problem_generator_graph.invoke(
        {
            "grade": grade,
            "topic_id": real_topic_id,
            "theme": theme,
            "weakness_note": weakness_note,
            "recent_exprs": list(RECENT_EXPRS[-8:]),
        }
    )
    expr_val = str(gen_out.get("problem", {}).get("expr", "")).strip()
    if expr_val:
        RECENT_EXPRS.append(expr_val)
        if len(RECENT_EXPRS) > 12:
            del RECENT_EXPRS[:-12]
    return {
        "grade": grade,
        "theme": theme,
        "topic_id": real_topic_id,
        "mode": mode,
        "reason": reason,
        "revenge_mistake_id": revenge_mistake_id,
        "gen_out": gen_out,
    }


def _trigger_prefetch(grade: int, theme: str, topic_id: str = "auto", force: bool = False) -> None:
    """触发后台预生成（非阻塞，立刻返回）。"""
    theme = theme if theme in THEMES else "dinosaur"
    key = (grade, theme, topic_id)
    with _PREFETCH_LOCK:
        existing = _PREFETCH_FUTURES.get(key)
        if not force and existing is not None and not existing.cancelled():
            return
        _PREFETCH_FUTURES[key] = _PREFETCH_POOL.submit(_generate_bundle, grade, theme, topic_id)


def _pop_or_generate(grade: int, theme: str, topic_id: str) -> dict[str, Any]:
    """优先直接取出后台预生成好的题（毫秒级）；没命中再实时生成。"""
    theme = theme if theme in THEMES else "dinosaur"
    key = (grade, theme, topic_id)
    with _PREFETCH_LOCK:
        fut = _PREFETCH_FUTURES.pop(key, None)
    if fut is not None:
        try:
            return fut.result(timeout=30)
        except Exception:
            pass
    return _generate_bundle(grade, theme, topic_id)


class NewProblemReq(BaseModel):
    grade: int = 3
    theme: str = "dinosaur"
    topic_id: str = "auto"  # "auto" 表示由系统按薄弱点/错题复仇自动挑选


class InteractReq(BaseModel):
    session_id: str
    action: Literal["submit", "highlight", "diagram", "split", "chat"]
    user_input: str = ""


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/init")
def api_init(grade: int = 3):
    # 打开页面瞬间就在后台悄悄预生成第一题，等孩子点“开始新冒险”时直接秒出！
    _trigger_prefetch(grade=grade, theme="dinosaur", topic_id="auto")
    return {
        "grade": grade,
        "profile": memory.get_profile(),
        "themes": [
            {"id": "dinosaur", "name": "恐龙探险岛", "emoji": "🦖", "color": "#2EC4B6"},
            {"id": "space", "name": "太空补给站", "emoji": "🚀", "color": "#4F86F7"},
            {"id": "bakery", "name": "魔法面包店", "emoji": "🧁", "color": "#FF8C42"},
            {"id": "zoo", "name": "动物运动会", "emoji": "🐼", "color": "#9B5DE5"},
        ],
        "topics": [
            {"id": t["id"], "name": t["topic_name"], "difficulty": t["difficulty"]}
            for t in kb.list_topics(grade=grade)
        ],
        "recommendation": memory.pick_next_recommendation(grade=grade),
    }


@app.post("/api/problem/prefetch")
def api_prefetch(req: NewProblemReq):
    """前端切换主题或专题时静默调用，提前在后台把题准备好。"""
    _trigger_prefetch(grade=req.grade, theme=req.theme, topic_id=req.topic_id)
    return {"ok": True}


@app.post("/api/problem/new")
def api_new_problem(req: NewProblemReq):
    theme = req.theme if req.theme in THEMES else "dinosaur"
    bundle = _pop_or_generate(req.grade, theme, req.topic_id)
    gen_out = bundle["gen_out"]
    problem = gen_out["problem"]
    session_id = uuid.uuid4().hex[:12]

    SESSIONS[session_id] = {
        "grade": req.grade,
        "problem": problem,
        "wrong_count": 0,
        "wrong_inputs": [],
        "revenge_mistake_id": bundle["revenge_mistake_id"],
        "finished": False,
        "last_diagnosis": "",
        "theme": theme,
        "requested_topic_id": req.topic_id,
    }

    # 孩子开始读当前题的同时，后台已经悄悄把下一道备选好！
    _trigger_prefetch(grade=req.grade, theme=theme, topic_id=req.topic_id)

    return {
        "session_id": session_id,
        "mode": bundle["mode"],
        "reason": bundle["reason"],
        "title": problem.get("title", "数学小探险"),
        "question": problem.get("question", ""),
        "unit": problem.get("unit", ""),
        "topic_id": problem.get("topic_id", bundle["topic_id"]),
        "theme": theme,
        "attempts": gen_out.get("attempts", 1),
        "verify_ok": gen_out.get("verify_ok", True),
    }


@app.post("/api/problem/interact")
def api_interact(req: InteractReq):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="题目会话不存在或已过期，请重新开启新冒险")

    out = tutor_graph.invoke(
        {
            "grade": sess["grade"],
            "problem": sess["problem"],
            "action": req.action,
            "user_input": req.user_input,
            "wrong_count": sess["wrong_count"],
        }
    )

    if req.action == "submit":
        sess["wrong_count"] = out.get("wrong_count", sess["wrong_count"])
        check_res = out.get("check_result") or {}
        if not check_res.get("correct") and req.user_input.strip():
            sess["wrong_inputs"].append(req.user_input.strip())
            sess["last_diagnosis"] = check_res.get("reason", "")

    reward = None
    solved = bool(out.get("solved"))
    reveal = bool(out.get("reveal_solution"))

    # 通关或第 3 次揭晓答案时，写入第 4 步的 SQLite 记忆与错题本
    if (solved or reveal) and not sess["finished"]:
        sess["finished"] = True
        reward = memory.record_result(
            grade=sess["grade"],
            problem=sess["problem"],
            solved=solved,
            wrong_count=sess["wrong_count"],
            wrong_inputs=sess["wrong_inputs"],
            diagnosis=sess["last_diagnosis"],
            revenge_mistake_id=sess["revenge_mistake_id"],
        )
        # 如果本题有错题记录或刚攻克复仇题，刷新后台 auto 预生成，确保下一关精准反映最新学情！
        if reward.get("mistake_logged") or reward.get("revenge_cleared"):
            _trigger_prefetch(
                grade=sess["grade"],
                theme=sess.get("theme", "dinosaur"),
                topic_id="auto",
                force=True,
            )

    return {
        "reply": out.get("reply", ""),
        "solved": solved,
        "reveal_solution": reveal,
        "wrong_count": sess["wrong_count"],
        "extra": out.get("extra_payload") or {},
        "reward": reward,
    }


@app.get("/api/parent/report")
def api_parent_report(grade: int = 3):
    return memory.get_parent_report(grade=grade)


if __name__ == "__main__":
    print("🚀 数学小侦探 · 冒险岛启动中！请在浏览器打开：http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
