"""第 3 步：基于 LangGraph 的小学数学教学核心循环（Loop + Context + Deterministic Tools）。

包含两个清晰的状态图：
1. problem_generator_graph（出题 + 代码自检闭环）：
   retrieve_knowledge -> generate_problem -> verify_problem
   如果 Python 验算发现算式错了或结果超纲，自动打回重出（最多 3 次），保证零错题！
2. tutor_graph（判题 + 魔法求助 + 分级引导）：
   - 提交答案：先走 Python check_answer() 确定性判题，再由模型按错误次数给出不剧透的温柔引导。
   - 魔法按钮：划重点 / 画 SVG 线段图 / 拆成小问题 / 自由提问。
"""

from functools import lru_cache
import html
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from math_tools import calc_time_expr, check_answer, parse_time_str, safe_calc
from retriever import MathKnowledgeBase

# 加载本项目的 .env（DeepSeek 配置）
load_dotenv(Path(__file__).resolve().parent / ".env")

THEMES = {
    "dinosaur": "恐龙探险岛（三角龙、霸王龙、恐龙蛋、探险吉普车）",
    "space": "太空补给站（小宇航员、能量水晶、太空果汁、火箭零件）",
    "bakery": "魔法面包店（星星饼干、彩虹蛋糕、魔法糖果、小狐狸烘焙师）",
    "zoo": "动物运动会（小兔子、小松鼠、熊猫裁判、金牌胡萝卜）",
}


@lru_cache(maxsize=4)
def get_llm(temperature: float = 0.7) -> ChatOpenAI:
    """创建并缓存 DeepSeek ChatOpenAI 客户端，复用底层 HTTPS 连接池。"""
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()
    if not api_key:
        raise RuntimeError("未找到 DEEPSEEK_API_KEY，请检查 math-adventure/.env")
    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
    )


def _extract_json(text: str) -> dict[str, Any]:
    """容错提取模型返回的 JSON 对象。"""
    cleaned = text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def render_diagram_svg(diagram: dict[str, Any] | None) -> str:
    """用确定性 Python 代码把结构化图解数据画成清晰的彩色 SVG 线段图，绝不画歪。"""
    if not diagram or not diagram.get("bars"):
        return ""
    bars = diagram["bars"][:4]
    title = html.escape(str(diagram.get("title", "数量关系线段图")))
    colors = ["#4F86F7", "#FF8C42", "#2EC4B6", "#9B5DE5"]

    max_units = max(max(1, int(b.get("segments", 1))) for b in bars)
    seg_w = min(72, max(40, int(300 / max(1, max_units))))
    row_h = 54
    svg_h = 54 + len(bars) * row_h + 18
    svg_w = 520

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" '
        f'style="width:100%;max-width:{svg_w}px;height:auto;background:#FFFDF7;'
        f'border-radius:14px;border:2px dashed #FFD166;">',
        f'<text x="20" y="30" font-size="15" font-weight="bold" fill="#2B2D42">🎨 {title}</text>',
    ]

    for idx, bar in enumerate(bars):
        y = 52 + idx * row_h
        label = html.escape(str(bar.get("label", f"量{idx+1}")))
        segs = max(1, min(8, int(bar.get("segments", 1))))
        unit_text = html.escape(str(bar.get("unit_text", "")))
        extra = html.escape(str(bar.get("extra", "")))
        color = colors[idx % len(colors)]

        # 左侧标签
        parts.append(
            f'<text x="20" y="{y + 22}" font-size="14" font-weight="600" fill="#333">{label}</text>'
        )
        start_x = 128
        for s in range(segs):
            x = start_x + s * (seg_w + 4)
            parts.append(
                f'<rect x="{x}" y="{y + 4}" width="{seg_w}" height="28" rx="7" '
                f'fill="{color}" fill-opacity="0.88" stroke="#fff" stroke-width="1.5"/>'
            )
            if unit_text:
                parts.append(
                    f'<text x="{x + seg_w / 2}" y="{y + 23}" text-anchor="middle" '
                    f'font-size="12" font-weight="bold" fill="#fff">{unit_text}</text>'
                )

        # 如果有“多几/少几”的附加虚线段
        if extra:
            ex = start_x + segs * (seg_w + 4) + 2
            parts.append(
                f'<rect x="{ex}" y="{y + 4}" width="64" height="28" rx="7" '
                f'fill="#FFE5EC" stroke="#EF476F" stroke-width="2" stroke-dasharray="4 3"/>'
            )
            parts.append(
                f'<text x="{ex + 32}" y="{y + 23}" text-anchor="middle" '
                f'font-size="12" font-weight="bold" fill="#D90429">{extra}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


# ============================================================================
# 图 1：出题 + Python 确定性验算自检闭环（Problem Generator Graph）
# ============================================================================


def _pick_variation_hint(topic_id: str) -> str:
    """每次出题用 Python 随机生成不同的子题型与数字锚点，彻底打破大模型抄示例数字的偷懒毛病。"""
    if topic_id == "time_calc":
        h = random.choice([7, 8, 9, 10, 11, 13, 14, 15, 16])
        m = random.choice([15, 25, 30, 35, 40, 45, 50])
        delta = random.choice([20, 25, 30, 35, 40, 50, 55])
        variant = random.choice([
            f"【求到达时刻】从 {h:02d}:{m:02d} 出发/开始，经过 {delta} 分钟，问几点几分结束？（expr 必须用 '{h:02d}:{m:02d} + {delta}'，answer_type='time'）",
            f"【倒推开始时刻】已知 {h+1:02d}:{m:02d} 结束/到达，活动一共用了 {delta} 分钟，问是几点几分开始的？（expr 必须用 '{h+1:02d}:{m:02d} - {delta}'，answer_type='time'）",
            f"【求经过多少分钟】活动分成两段，第一段 {random.choice([15, 20, 25, 30])} 分钟，第二段 {random.choice([15, 20, 25, 35])} 分钟，中间休息 {random.choice([5, 10])} 分钟，问一共经过了多少分钟？（answer_type='number'，unit='分钟'）",
        ])
        return variant

    if topic_id == "multiple":
        base = random.randint(4, 12)
        mult = random.randint(2, 5)
        extra = random.randint(2, 9)
        return random.choice([
            f"【几倍多几】基准数选 {base}，倍数选 {mult}，再多 {extra}，求目标量。",
            f"【几倍少几】基准数选 {base}，倍数选 {mult}，再少 {extra}（确保结果为正数），求目标量。",
            f"【求两者一共】基准数选 {base}，另一个是它的 {mult} 倍，问两者一共有多少？",
        ])

    if topic_id == "unitary":
        unit_val = random.randint(4, 9)
        n1 = random.randint(3, 6)
        n2 = random.choice([x for x in range(4, 9) if x != n1])
        return random.choice([
            f"【归一问题】已知 {n1} 份一共是 {unit_val * n1}，照这样计算，{n2} 份一共是多少？",
            f"【归总问题】每份 {unit_val} 个可以分 {n1} 份；如果改成每份 {random.choice([2, 3, 4, 6])} 个（确保整除）或总数重分，先求总数再除。",
        ])

    if topic_id == "two_step_mix":
        price = random.randint(5, 12)
        qty = random.randint(3, 7)
        total = price * qty + random.randint(10, 35)
        return random.choice([
            f"【购物找零】带了 {total}，买了 {qty} 个单价 {price} 的物品，问还剩多少？",
            f"【分装剩余】一共有 {total} 个物品，每盒装 {price} 个，装了 {qty} 盒，还剩多少个没装？",
        ])

    if topic_id == "sum_diff":
        diff = random.choice([6, 8, 10, 12, 14, 16, 18])
        small = random.randint(12, 30)
        return f"【移多补少】两个角色数量分别是 {small + diff} 和 {small}，问多的给少的几个，两人就同样多？"

    if topic_id == "perimeter":
        length = random.randint(6, 15)
        width = random.randint(3, length - 2)
        return random.choice([
            f"【长方形四周】长 {length} 米、宽 {width} 米，求四周一圈总长。",
            f"【一面靠墙围篱笆】长 {length} 米、宽 {width} 米的长方形菜地，长边靠墙只需围另外三条边，求篱笆长度。",
            f"【正方形跑圈】边长 {random.randint(5, 12)} 米的正方形场地，绕着跑 {random.choice([2, 3])} 圈一共跑多少米？",
        ])

    return f"请自由选择全新数字（随机种子 {random.randint(100, 999)}），切勿重复旧题数字。"


class GeneratorState(TypedDict, total=False):
    grade: int
    topic_id: str
    theme: str
    weakness_note: str          # 第 4 步会从错题本注入薄弱点提示
    recent_exprs: list[str]     # 最近已出过的算式，防止连续出雷同数字
    variation_hint: str         # 每次随机抽取的子题型和数字方向
    knowledge_context: str
    problem: dict[str, Any]
    verify_ok: bool
    verify_error: str
    attempts: int


_kb = MathKnowledgeBase()


def retrieve_knowledge_node(state: GeneratorState) -> dict[str, Any]:
    """节点 1：从知识库检索当前专题的防超纲红线 + 母题卡片。"""
    grade = state.get("grade", 3)
    topic_id = state.get("topic_id", "multiple")
    card = _kb.get_topic(topic_id, grade=grade)
    if not card:
        card = _kb.list_topics(grade=grade)[0]
    ctx = _kb.format_for_prompt(card, grade=grade)
    return {
        "topic_id": card["id"],
        "knowledge_context": ctx,
        "variation_hint": _pick_variation_hint(card["id"]),
        "attempts": 0,
        "verify_ok": False,
        "verify_error": "",
    }


def generate_problem_node(state: GeneratorState) -> dict[str, Any]:
    """节点 2：结合趣味主题、知识卡片和随机变体指令生成全新三年级应用题（严格 JSON）。"""
    llm = get_llm(temperature=0.85)
    theme_key = state.get("theme", "dinosaur")
    theme_desc = THEMES.get(theme_key, THEMES["dinosaur"])
    weakness = state.get("weakness_note", "")
    prev_err = state.get("verify_error", "")
    recent_exprs = state.get("recent_exprs") or []
    # 如果上次打回重出，顺手再换一个全新变体，确保数字不重样
    variation = _pick_variation_hint(state.get("topic_id", "multiple")) if prev_err else state.get("variation_hint", "")

    retry_hint = ""
    if prev_err:
        retry_hint = f"\n⚠️ 上一次出题未通过程序验算，原因：{prev_err}。请修正算式和数字重新出题！"
    weakness_hint = f"\n🎯 孩子近期薄弱点提示：{weakness}（请针对性强化，但难度保持友善）" if weakness else ""
    recent_hint = f"\n🚫 严禁重复使用最近出过的算式/数字：{recent_exprs}" if recent_exprs else ""

    prompt = f"""你是深受小学三年级孩子喜爱的“数学小侦探”出题老师。
请严格依据下面的课标知识卡片，围绕主题【{theme_desc}】编写一道**全新、有趣、生动**的小学三年级应用题。

{state["knowledge_context"]}

🎲 【本题必须采用的题型与数字要求】（请严格按此数字和问法编故事，绝不要照抄母题或示例数字！）：
{variation}
{weakness_hint}
{recent_hint}
{retry_hint}

请只返回一个合法的 JSON 对象（不要有多余文字），字段格式如下：
{{
  "title": "有趣的关卡小标题（6~12字）",
  "question": "生动清晰的应用题题干（2~3句话，数字简单合理，适合三年级）",
  "answer_type": "number 或 time（只有问“几点几分/什么时刻”时才填 time，其余一律填 number）",
  "expr": "若 answer_type 为 number 填四则算式（如 a * b + c）；若为 time 必须填标准时刻算式（如 HH:MM + 分钟 或 HH:MM - 分钟）",
  "answer": "若为 number 填整数；若为 time 必须填 HH:MM 字符串",
  "unit": "若为 number 填单位如 只/颗/米/分钟；若为 time 填空字符串 \"\"",
  "highlights": ["题干中必须划重点的2~4个关键词短语，必须是题干里的原文子串"],
  "sub_step": {{
    "prompt": "把这道题拆成第一步：我们先要算出什么？",
    "options": ["正确第一步选项", "干扰选项A", "干扰选项B"],
    "correct_index": 0,
    "explanation": "选对后的简短夸奖与提示（不直接说出最终总答案）"
  }},
  "diagram": {{
    "title": "线段图小标题",
    "bars": [
      {{"label": "基准量名称", "segments": 1, "unit_text": "6只", "extra": ""}},
      {{"label": "目标量名称", "segments": 3, "unit_text": "6只", "extra": "+2只"}}
    ]
  }},
  "praise": "孩子答对时的2句热情表扬+一句话总结关键思路（充满童趣，贴合本关主题）",
  "hint_1": "孩子第1次答错时的温柔鼓励与方向线索（严禁直接说出最终答案和完整算式，不超过60字）",
  "hint_2": "孩子第2次答错时的更具体第一步提示，并建议点【画图看】或【拆一步】（严禁说出最终答案，不超过65字）",
  "steps": ["第一步算式和简短解释", "第二步算式和简短解释"]
}}"""

    resp = llm.invoke(prompt)
    attempts = state.get("attempts", 0) + 1
    try:
        problem = _extract_json(str(resp.content))
        problem["topic_id"] = state["topic_id"]
        problem["theme"] = theme_key
        return {"problem": problem, "attempts": attempts, "verify_error": ""}
    except Exception as e:
        return {"problem": {}, "attempts": attempts, "verify_ok": False, "verify_error": f"JSON解析失败: {e}"}


def verify_problem_node(state: GeneratorState) -> dict[str, Any]:
    """节点 3：调用确定性验算守门员！既验算术，也防“问几点几分却答几分钟”的答非所问。"""
    problem = state.get("problem") or {}
    q = str(problem.get("question", ""))
    expr = str(problem.get("expr", ""))
    if not q or not expr:
        return {"verify_ok": False, "verify_error": "缺少 question 或 expr 字段"}

    # 去重检查：如果算式跟最近几道题完全雷同，直接打回换新数字！
    norm_expr = expr.replace(" ", "")
    recent_norm = {e.replace(" ", "") for e in (state.get("recent_exprs") or [])}
    if norm_expr in recent_norm:
        return {"verify_ok": False, "verify_error": f"算式 {expr} 与最近刚出过的题目重复，请换全新数字！"}

    asks_clock_time = any(k in q for k in ("几点几分", "几时几分", "几点", "什么时刻", "钟表上显示"))
    is_time_type = problem.get("answer_type") == "time" or (":" in expr) or (":" in str(problem.get("answer", "")))

    if asks_clock_time and not is_time_type:
        return {
            "verify_ok": False,
            "verify_error": "题干问的是“几点几分”，answer_type 必须为 time，expr 必须为 'HH:MM + 分钟数'，answer 必须为 'HH:MM'，不能用分钟数充当答案！",
        }

    if is_time_type:
        tcalc = calc_time_expr(expr)
        if not tcalc["ok"]:
            return {"verify_ok": False, "verify_error": tcalc["error"]}
        real_time = tcalc["value"]
        claimed_t = parse_time_str(str(problem.get("answer", "")))
        if claimed_t is None or f"{claimed_t[0]:02d}:{claimed_t[1]:02d}" != real_time:
            return {
                "verify_ok": False,
                "verify_error": f"时刻算式 {expr} 算出 {real_time}，与声称答案 {problem.get('answer')} 不一致",
            }
        problem["answer_type"] = "time"
        problem["answer"] = real_time
        problem["unit"] = ""
        problem["svg"] = render_diagram_svg(problem.get("diagram"))
        return {"problem": problem, "verify_ok": True, "verify_error": ""}

    calc = safe_calc(expr)
    if not calc["ok"]:
        return {"verify_ok": False, "verify_error": f"算式无法计算: {calc.get('error')}"}

    real_val = calc["value"]
    claimed = problem.get("answer")
    if not isinstance(real_val, int) or not (1 <= real_val <= 1000):
        return {"verify_ok": False, "verify_error": f"答案 {real_val} 不是三年级适合的 1~1000 正整数"}

    if claimed is None or abs(float(real_val) - float(claimed)) > 1e-6:
        return {
            "verify_ok": False,
            "verify_error": f"算式 {expr} 算出 {real_val}，与声称答案 {claimed} 不一致",
        }

    # 验算通过！同时预生成 SVG 线段图
    problem["answer_type"] = "number"
    problem["answer"] = real_val
    problem["svg"] = render_diagram_svg(problem.get("diagram"))
    return {"problem": problem, "verify_ok": True, "verify_error": ""}


def _route_after_verify(state: GeneratorState) -> Literal["retry", "fallback", "done"]:
    if state.get("verify_ok"):
        return "done"
    if state.get("attempts", 0) < 3:
        return "retry"
    return "fallback"


def fallback_problem_node(state: GeneratorState) -> dict[str, Any]:
    """兜底节点：万一连续 3 次出题验算都未通过，直接使用经过校验的经典母题。"""
    card = _kb.get_topic(state.get("topic_id", "multiple"), grade=state.get("grade", 3))
    seed = card["seed_problem"]
    problem = {
        "title": f"经典挑战：{card['topic_name'][:8]}",
        "question": seed["question"],
        "expr": seed["expr"],
        "answer": seed["answer"],
        "unit": "",
        "highlights": card.get("keywords", [])[:3],
        "sub_step": {
            "prompt": "我们先想第一步：这道题里最关键的已知数字是哪两个？",
            "options": ["先读第一句话找基准数", "直接把所有数字加起来", "随便猜一个数"],
            "correct_index": 0,
            "explanation": "太棒了！做应用题永远先找清楚第一步要算什么！",
        },
        "diagram": {"title": card["topic_name"], "bars": []},
        "praise": f"哇，小侦探太厉害啦！答案 {seed['answer']} 完全正确，你已经掌握这道题的破案秘诀啦！🎉",
        "hint_1": "没关系呀！先把题目里的两个关键数字圈出来，想想它们之间是“加减”还是“几倍”关系？",
        "hint_2": "再靠近一点点啦！点一下上面的【拆一步】按钮，先搞定第一步，答案马上就出来！",
        "steps": seed["steps"],
        "topic_id": card["id"],
        "theme": state.get("theme", "dinosaur"),
        "svg": "",
    }
    return {"problem": problem, "verify_ok": True}


def build_generator_graph():
    g = StateGraph(GeneratorState)
    g.add_node("retrieve_knowledge", retrieve_knowledge_node)
    g.add_node("generate_problem", generate_problem_node)
    g.add_node("verify_problem", verify_problem_node)
    g.add_node("fallback_problem", fallback_problem_node)

    g.add_edge(START, "retrieve_knowledge")
    g.add_edge("retrieve_knowledge", "generate_problem")
    g.add_edge("generate_problem", "verify_problem")
    g.add_conditional_edges(
        "verify_problem",
        _route_after_verify,
        {"done": END, "retry": "generate_problem", "fallback": "fallback_problem"},
    )
    g.add_edge("fallback_problem", END)
    return g.compile()


# ============================================================================
# 图 2：判题 & 3 级不剧透启发式引导（Tutor Graph）
# ============================================================================


class TutorState(TypedDict, total=False):
    grade: int
    problem: dict[str, Any]
    action: Literal["submit", "highlight", "diagram", "split", "chat"]
    user_input: str
    wrong_count: int            # 本题已答错次数（控制不剧透的引导层级）
    check_result: dict[str, Any]
    reply: str
    solved: bool
    reveal_solution: bool
    extra_payload: dict[str, Any]


def tutor_dispatch_node(state: TutorState) -> dict[str, Any]:
    """根据孩子的动作分流：先做确定性判断，绝不乱来。"""
    action = state.get("action", "submit")
    problem = state["problem"]

    if action == "highlight":
        kws = problem.get("highlights") or []
        return {
            "reply": f"🔍 侦探放大镜已开启！快看题目里发光的关键词：**{'、'.join(kws)}**，它们藏着数字之间的秘密关系哦！",
            "solved": False,
            "extra_payload": {"highlights": kws},
        }

    if action == "diagram":
        svg = problem.get("svg") or render_diagram_svg(problem.get("diagram"))
        return {
            "reply": "🎨 我把题目画成彩色线段图啦！数一数有几段、每段是多少，是不是一下子清楚多了？",
            "solved": False,
            "extra_payload": {"svg": svg},
        }

    if action == "split":
        sub = problem.get("sub_step") or {}
        return {
            "reply": f"🧩 咱们把大怪兽拆成小步！**第一步**：{sub.get('prompt', '先想想第一步要算什么？')}",
            "solved": False,
            "extra_payload": {"sub_step": sub},
        }

    if action == "submit":
        res = check_answer(state.get("user_input", ""), problem["answer"])
        return {"check_result": res}

    return {}


def _route_tutor(state: TutorState) -> Literal["done", "praise", "guide", "chat"]:
    action = state.get("action", "submit")
    if action in ("highlight", "diagram", "split"):
        return "done"
    if action == "chat":
        return "chat"
    res = state.get("check_result") or {}
    if res.get("correct"):
        return "praise"
    return "guide"


def praise_node(state: TutorState) -> dict[str, Any]:
    """答对了：直接秒回预生成的专属夸奖 + 分步复盘（0ms 零延迟，立刻撒花！）。"""
    problem = state["problem"]
    praise_text = (problem.get("praise") or "").strip()
    if not praise_text:
        praise_text = (
            f"哇，太棒啦小侦探！答案 **{problem['answer']}{problem.get('unit', '')}** 完全正确！"
            f"你的思路超级清晰，继续冲下一关吧！🎉"
        )
    steps = problem.get("steps") or []
    if steps:
        steps_line = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps))
        reply = f"{praise_text}\n\n✨ 破案复盘：\n{steps_line}"
    else:
        reply = praise_text
    return {
        "reply": reply,
        "solved": True,
        "reveal_solution": True,
        "extra_payload": {"steps": steps},
    }


def guide_node(state: TutorState) -> dict[str, Any]:
    """答错了：0ms 秒回精准诊断 + 预生成的不剧透分级线索（彻底消除等待卡顿）。"""
    problem = state["problem"]
    res = state.get("check_result") or {}
    wrong_count = state.get("wrong_count", 0) + 1

    # 超过 3 次才温柔揭晓完整步骤，避免孩子受挫
    if wrong_count >= 3:
        steps_text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(problem.get("steps", [])))
        reply = (
            f"没关系呀小侦探，这道题确实有点绕！咱们一起把案子破了吧：\n"
            f"{steps_text}\n"
            f"所以最终答案是 **{problem['answer']}{problem.get('unit', '')}** ✨\n"
            f"我已经帮你记进秘密笔记本了，下次遇到类似的小怪兽你一定能秒杀它！"
        )
        return {
            "wrong_count": wrong_count,
            "reply": reply,
            "solved": False,
            "reveal_solution": True,
            "extra_payload": {"steps": problem.get("steps", []), "answer": problem["answer"]},
        }

    extra: dict[str, Any] = {}
    # 如果孩子列对了算式但算术算错了（如 3×8=26），直接秒回精准算术提醒！
    if res.get("left_value") is not None:
        reply = f"💡 哎呀差一点点！{res.get('reason')} 算式思路很接近啦，重新仔细算一遍试试！"
    elif not res.get("ok"):
        # 输入看不清（比如写了“不会”或乱码）
        reply = f"🙂 {res.get('reason')} 如果卡住了，可以点上面的 🔍划重点 或 🎨画图看 找线索哦！"
    elif wrong_count == 1:
        hint1 = (problem.get("hint_1") or "").strip() or "没关系呀！再仔细读一遍题目里的关键数字，看看谁和谁有关系？"
        reply = f"🤔 差一点点！你刚才填了「{res.get('parsed_value')}」，还没命中真相哦～\n\n🔍 我先帮你把题目重点标亮啦！\n💡 线索 1：{hint1}"
        extra["auto_highlights"] = problem.get("highlights") or []
    else:
        hint2 = (problem.get("hint_2") or "").strip() or "咱们把题目拆成两小步，点一下上面的【🎨 画图看】或【🧩 拆一步】吧！"
        reply = f"🧭 加油小侦探！你刚才填了「{res.get('parsed_value')}」，离答案越来越近啦～\n\n🎨 我把彩色线段图展开给你看！\n💡 线索 2：{hint2}"
        extra["auto_svg"] = problem.get("svg") or render_diagram_svg(problem.get("diagram"))

    return {
        "wrong_count": wrong_count,
        "reply": reply,
        "solved": False,
        "reveal_solution": False,
        "extra_payload": extra,
    }


def chat_node(state: TutorState) -> dict[str, Any]:
    """孩子自由提问：结合当前题干解答疑惑，严禁直接剧透最终答案。"""
    llm = get_llm(temperature=0.6)
    problem = state["problem"]
    prompt = (
        f"你是温柔有趣的小学三年级数学探险小助手（严禁使用方程）。\n"
        f"当前题目：{problem['question']}\n"
        f"孩子提问：{state.get('user_input')}\n"
        f"请用三年级听得懂的话耐心解答他的疑问（2~3句话），引导他自己想出下一步，**不要直接说出最终答案 {problem['answer']}**。"
    )
    resp = llm.invoke(prompt)
    return {"reply": str(resp.content).strip(), "solved": False}


def build_tutor_graph():
    g = StateGraph(TutorState)
    g.add_node("dispatch", tutor_dispatch_node)
    g.add_node("praise", praise_node)
    g.add_node("guide", guide_node)
    g.add_node("chat", chat_node)

    g.add_edge(START, "dispatch")
    g.add_conditional_edges(
        "dispatch",
        _route_tutor,
        {"done": END, "praise": "praise", "guide": "guide", "chat": "chat"},
    )
    g.add_edge("praise", END)
    g.add_edge("guide", END)
    g.add_edge("chat", END)
    return g.compile()


# 编译好的全局图实例，方便直接导入调用
problem_generator_graph = build_generator_graph()
tutor_graph = build_tutor_graph()
