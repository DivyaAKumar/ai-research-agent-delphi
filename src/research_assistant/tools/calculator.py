"""Safe AST-based arithmetic calculator tool (never uses eval or exec)."""

import ast
import math

from pydantic import ValidationError

from research_assistant.schemas import CalculatorInput, CalculatorOutput

MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 1000.0
MAX_LARGE_BASE = 1_000_000.0
MAX_EXPONENT_FOR_LARGE_BASE = 10.0


def _apply_binary_operator(operator: ast.operator, left: float, right: float) -> float:
    if isinstance(operator, ast.Add):
        return left + right
    if isinstance(operator, ast.Sub):
        return left - right
    if isinstance(operator, ast.Mult):
        return left * right
    if isinstance(operator, ast.Div):
        if right == 0.0:
            raise ZeroDivisionError("Division by zero is undefined.")
        return left / right
    if isinstance(operator, ast.FloorDiv):
        if right == 0.0:
            raise ZeroDivisionError("Division by zero is undefined.")
        return left // right
    if isinstance(operator, ast.Mod):
        if right == 0.0:
            raise ZeroDivisionError("Modulo by zero is undefined.")
        return left % right
    if isinstance(operator, ast.Pow):
        if abs(right) > MAX_EXPONENT or (
            abs(left) > MAX_LARGE_BASE and abs(right) > MAX_EXPONENT_FOR_LARGE_BASE
        ):
            raise ValueError("Exponent exceeds safe calculation limits.")
        power = left**right
        if isinstance(power, complex):
            raise ValueError("Complex number results are not supported.")
        return float(power)
    raise ValueError(f"Unsupported binary operator: {type(operator).__name__}.")


def _evaluate_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants (int or float) are allowed.")
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate_ast_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}.")
    if isinstance(node, ast.BinOp):
        left = _evaluate_ast_node(node.left)
        right = _evaluate_ast_node(node.right)
        return _apply_binary_operator(node.op, left, right)
    raise ValueError(f"Unsupported expression element: {type(node).__name__}.")


def evaluate_expression(expression: str) -> CalculatorOutput:
    """Safely evaluate a basic arithmetic expression and return a structured result."""
    if not isinstance(expression, str):
        return CalculatorOutput(
            expression=str(expression)[:MAX_EXPRESSION_LENGTH],
            result=None,
            error="Invalid expression: expected a string.",
        )

    if len(expression) > MAX_EXPRESSION_LENGTH:
        return CalculatorOutput(
            expression=expression.strip()[:MAX_EXPRESSION_LENGTH],
            result=None,
            error=f"Invalid expression: must not exceed {MAX_EXPRESSION_LENGTH} characters.",
        )

    try:
        validated = CalculatorInput(expression=expression)
    except ValidationError:
        return CalculatorOutput(
            expression=expression.strip()[:MAX_EXPRESSION_LENGTH],
            result=None,
            error=(
                f"Invalid expression: must be 1 to {MAX_EXPRESSION_LENGTH} "
                "non-whitespace characters."
            ),
        )

    try:
        parsed = ast.parse(validated.expression, mode="eval")
        value = _evaluate_ast_node(parsed)
        if not math.isfinite(value):
            raise ValueError("Result is not a finite number.")
        normalized = 0.0 if value == 0.0 else float(value)
        return CalculatorOutput(expression=validated.expression, result=normalized, error=None)
    except (ZeroDivisionError, SyntaxError, OverflowError, ValueError, TypeError) as exc:
        return CalculatorOutput(
            expression=validated.expression,
            result=None,
            error=str(exc),
        )


def calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression and return JSON matching `CalculatorOutput`.

    Supports `+`, `-`, `*`, `/`, `//`, `%`, `**`, parentheses, decimals, and unary `+`/`-`.
    Rejects function calls, variables, booleans, and unsafe exponents.
    """
    return evaluate_expression(expression).model_dump_json()
