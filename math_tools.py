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


def check_answer(user_input: str, expected_answer: int | float) -> dict[str, Any]:
    """确定性批改孩子的回答。

    支持以下多种自然输入：
    - 纯数字："24"
    - 带单位或文字："24个" / "答：24只恐龙"
    - 完整等式："3×8=24"（会同时检查等式左边算得对不对！）
    - 纯算式："3×8"（帮孩子算出结果并比对）
    """
    raw = user_input.strip()
    if not raw:
        return {"ok": False, "correct": False, "reason": "还没有输入答案哦"}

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
