"""第 1 步：确定性数学验算与判题工具（绝不让大模型裸算）。

设计原则（对应 Harness 工具安全边界）：
1. 用 Python 标准库 `ast` 做白名单解析，绝不用危险的 `eval()`。
2. 兼容三年级孩子常见输入：中文乘除号（× ÷）、中文括号、带单位（如“24个”）、写算式（如“3×8=24”或“3*8”）。
"""

import ast
import operator
import re
from typing import Any

# 允许的运算白名单（防止注入任意代码）
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def normalize_expr(raw: str) -> str:
    """把小朋友常输入的中文符号统一成标准算术符号。"""
    text = raw.strip()
    replacements = {
        "×": "*",
        "x": "*",
        "X": "*",
        "÷": "/",
        "（": "(",
        "）": ")",
        "＋": "+",
        "－": "-",
        "＝": "=",
        " ": "",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _eval_ast(node: ast.AST) -> float:
    """递归安全求值：只允许数字和基础四则运算。"""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if type(node.op) in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("除数不能为 0")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError(f"不支持的表达式结构: {type(node).__name__}")


def safe_calc(expr: str) -> dict[str, Any]:
    """安全计算一个数学算式，返回结果或错误信息。"""
    cleaned = normalize_expr(expr)
    if not cleaned:
        return {"ok": False, "error": "算式不能为空"}
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_ast(tree)
        # 如果是整数值（如 24.0），转成 int 更符合小学数学阅读习惯
        if val.is_integer():
            val = int(val)
        else:
            val = round(val, 4)
        return {"ok": True, "expr": cleaned, "value": val}
    except Exception as e:
        return {"ok": False, "expr": cleaned, "error": str(e)}


def parse_time_str(raw: str) -> tuple[int, int] | None:
    """解析小学生常见的时刻写法，返回 (小时, 分钟)，如 (10, 5)。

    支持：10:05 / 10：05 / 10点05分 / 10点5分 / 10点零5分 / 10时5分 / 9点半 / 10点整 / 10点
    """
    text = raw.strip().replace("：", ":").replace("零", "0").replace(" ", "")
    # 1. 10:05 或 9:20
    m = re.search(r"(\d{1,2}):(\d{1,2})", text)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if 0 <= h <= 23 and 0 <= mi <= 59:
            return (h, mi)
    # 2. 9点半 / 9时半
    m = re.search(r"(\d{1,2})[点时]半", text)
    if m:
        h = int(m.group(1))
        if 0 <= h <= 23:
            return (h, 30)
    # 3. 10点05分 / 10点5分 / 10时5分 / 10点5
    m = re.search(r"(\d{1,2})[点时](\d{1,2})分?", text)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if 0 <= h <= 23 and 0 <= mi <= 59:
            return (h, mi)
    # 4. 10点整 / 10点 / 10时
    m = re.search(r"(\d{1,2})[点时]整?", text)
    if m:
        h = int(m.group(1))
        if 0 <= h <= 23:
            return (h, 0)
    return None


def calc_time_expr(expr: str) -> dict[str, Any]:
    """确定性计算时刻加减分钟算式，如 '09:20 + 45' -> '10:05'。"""
    text = expr.strip().replace("：", ":").replace(" ", "")
    m = re.fullmatch(r"(\d{1,2}):(\d{1,2})([+-])(\d+)", text)
    if not m:
        return {"ok": False, "error": f"时刻算式格式应为 HH:MM+分钟数 或 HH:MM-分钟数，当前为: {expr}"}
    h, mi, op, delta = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        return {"ok": False, "error": "起始时刻超出有效范围"}
    total = h * 60 + mi + (delta if op == "+" else -delta)
    if not (0 <= total < 24 * 60):
        return {"ok": False, "error": "计算结果跨天，超出小学三年级常见时刻范围"}
    rh, rmi = divmod(total, 60)
    return {"ok": True, "expr": text, "value": f"{rh:02d}:{rmi:02d}"}


def check_answer(user_input: str, expected_answer: int | float | str) -> dict[str, Any]:
    """确定性批改孩子的回答（支持纯数字、带单位、算式、以及 HH:MM 时刻）。"""
    raw = user_input.strip()
    if not raw:
        return {"ok": False, "correct": False, "reason": "还没有输入答案哦"}

    # 情况 0：标准答案是时刻（例如 "10:05"）
    if isinstance(expected_answer, str) and parse_time_str(expected_answer) is not None:
        exp_t = parse_time_str(expected_answer)
        user_t = parse_time_str(raw)
        if user_t is None:
            return {
                "ok": False,
                "correct": False,
                "reason": "这道题问的是几点几分哦，可以输入像 10:05 或 10点05分 这样的时刻！",
            }
        formatted = f"{user_t[0]:02d}:{user_t[1]:02d}"
        is_right = user_t == exp_t
        return {
            "ok": True,
            "correct": is_right,
            "parsed_value": formatted,
            "reason": "时刻完全正确！" if is_right else f"你填的时刻是 {formatted}，再注意 1 小时 = 60 分钟，重新推算一下吧！",
        }

    normalized = normalize_expr(raw)

    # 情况 1：孩子写了完整等式，例如 "3*8=24" 或 "(12+6)*2=36个"
    if "=" in normalized:
        left_part, right_part = normalized.split("=", 1)
        # 去掉右侧可能跟着的中文单位（如 "24个" -> "24"）
        right_num_match = re.search(r"-?\d+(?:\.\d+)?", right_part)
        left_calc = safe_calc(left_part)
        if left_calc["ok"] and right_num_match:
            right_val = float(right_num_match.group())
            if right_val.is_integer():
                right_val = int(right_val)
            # 先看等式本身算没算对
            if abs(float(left_calc["value"]) - float(right_val)) > 1e-6:
                return {
                    "ok": True,
                    "correct": False,
                    "parsed_value": right_val,
                    "left_value": left_calc["value"],
                    "reason": f"算式 {left_part} 算出来是 {left_calc['value']}，不是 {right_val} 哦，再检查一下计算！",
                }
            is_right = abs(float(right_val) - float(expected_answer)) < 1e-6
            return {
                "ok": True,
                "correct": is_right,
                "parsed_value": right_val,
                "reason": "算式和结果都完全正确！" if is_right else "算式本身算对了，但好像跟题目要求的数量还差一点，再读读题？",
            }

    # 情况 2：纯算式，例如 "3*8" 或 "(12+6)*2"
    pure_expr_calc = safe_calc(normalized)
    if pure_expr_calc["ok"]:
        val = pure_expr_calc["value"]
        is_right = abs(float(val) - float(expected_answer)) < 1e-6
        return {
            "ok": True,
            "correct": is_right,
            "parsed_value": val,
            "reason": "回答正确！" if is_right else f"你的结果是 {val}，离正确答案还差一点点，我们一起来看看线索吧！",
        }

    # 情况 3：带中文单位的回答，例如 "一共24个苹果" / "24元"
    nums = re.findall(r"-?\d+(?:\.\d+)?", normalized)
    if len(nums) == 1:
        val = float(nums[0])
        if val.is_integer():
            val = int(val)
        is_right = abs(float(val) - float(expected_answer)) < 1e-6
        return {
            "ok": True,
            "correct": is_right,
            "parsed_value": val,
            "reason": "回答正确！" if is_right else f"你填的是 {val}，再仔细检查一下题目里的数字关系哦！",
        }

    return {
        "ok": False,
        "correct": False,
        "reason": "小助手没看清你的最终答案，可以直接输入数字（如 24）或算式（如 3×8=24）哦！",
    }
