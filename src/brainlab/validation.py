"""Static candidate checks (syntax, type, unit hygiene) and full gate evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from brainlab.llm import AlphaIdea, SanitizedResearchContext

DEFAULT_THRESHOLDS = Path(__file__).resolve().parents[2] / "config" / "thresholds.yaml"

_VECTOR_REDUCER_OPS = (
    "vec_avg",
    "vec_sum",
    "vec_max",
    "vec_min",
    "vec_stddev",
    "vec_count",
    "vec_ir",
    "vec_norm",
    "vec_percentage",
    "vec_choose",
    "vec_powersum",
)
_GROUP_OPS = {
    "group_neutralize",
    "group_rank",
    "group_zscore",
    "group_mean",
    "group_median",
    "group_scale",
    "group_normalize",
    "group_backfill",
}
_STANDARD_GROUPS = {"market", "sector", "industry", "subindustry", "country", "exchange"}
_UNITLESS_PREFIXES = (
    "rank(",
    "zscore(",
    "group_rank(",
    "group_zscore(",
    "ts_zscore(",
    "ts_rank(",
    "scale(",
    "quantile(",
    "winsorize(",
    "normalize(",
    "sigmoid(",
    "tanh(",
    "sign(",
    "s_log_1p(",
    "ts_corr(",
    "ts_returns(",
)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str = "FAIL"
    location: tuple[int, int] | None = None
    expected_type: str = ""
    observed_type: str = ""


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    issues: list[ValidationIssue]
    operator_count: int
    field_count: int
    nesting_depth: int
    window_lengths: list[int]
    ast_node_count: int = 0
    canonical_expression: str = ""


@dataclass(frozen=True)
class GateResult:
    code: str
    passed: bool | None
    actual: float | str | None
    threshold: float | str | None
    message: str
    hard_gate: bool = True


def load_thresholds(path: Path = DEFAULT_THRESHOLDS) -> dict[str, Any]:
    try:
        result = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not load thresholds from {path}.") from exc
    if not isinstance(result, dict):
        raise ValueError("config/thresholds.yaml must contain a YAML mapping.")
    return result


def _nesting_depth(expression: str) -> int:
    depth = maximum = 0
    for character in expression:
        if character == "(":
            depth += 1
            maximum = max(maximum, depth)
        elif character == ")":
            depth -= 1
            if depth < 0:
                return maximum
    return maximum


def _balanced_parentheses(expression: str) -> bool:
    depth = 0
    for ch in expression:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _call_names(expression: str) -> list[str]:
    return re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression)


def _time_series_windows(expression: str) -> list[int]:
    return [
        int(value)
        for value in re.findall(
            r"\bts_[A-Za-z0-9_]+\s*\([^)]*,\s*(\d+)\s*\)", expression, re.IGNORECASE
        )
    ]


def _field_ids_in_expression(expression: str, field_ids: set[str]) -> set[str]:
    return {
        field_id
        for field_id in field_ids
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(field_id)}(?![A-Za-z0-9_])", expression)
    }


def _split_top_level_args(arg_str: str) -> list[str]:
    args: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in arg_str:
        if ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    tail = "".join(current).strip()
    if tail:
        args.append(tail)
    return args


def _iter_function_calls(expression: str) -> list[tuple[str, list[str]]]:
    calls: list[tuple[str, list[str]]] = []
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression):
        name = match.group(1)
        start = match.end()
        depth = 1
        pos = start
        while pos < len(expression) and depth > 0:
            if expression[pos] == "(":
                depth += 1
            elif expression[pos] == ")":
                depth -= 1
            pos += 1
        if depth == 0:
            arg_str = expression[start : pos - 1]
            calls.append((name, _split_top_level_args(arg_str)))
    return calls


def _is_bare_or_vec_field(arg: str, field_ids: set[str]) -> str | None:
    stripped = arg.strip()
    if stripped in field_ids:
        return stripped
    m = re.fullmatch(r"vec_[a-z0-9_]+\(\s*([A-Za-z0-9_]+)\s*\)", stripped)
    if m and m.group(1) in field_ids:
        return m.group(1)
    return None


def _is_unitless_expr(arg: str) -> bool:
    stripped = arg.strip().lower()
    if stripped.startswith(_UNITLESS_PREFIXES):
        return True
    try:
        float(stripped)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Structured FastExpr AST parser, type inference, domain & canonicalization
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"\s*(?:(?P<NUM>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<ID>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<OP>==|!=|<=|>=|&&|\|\||[+\-*/(),=<>!])"
    r"|(?P<BAD>.))"
)


@dataclass(frozen=True)
class ExprNode:
    start: int
    end: int


@dataclass(frozen=True)
class NumberNode(ExprNode):
    value: float
    raw: str


@dataclass(frozen=True)
class IdentNode(ExprNode):
    name: str


@dataclass(frozen=True)
class UnaryNode(ExprNode):
    op: str
    operand: ExprNode


@dataclass(frozen=True)
class BinaryNode(ExprNode):
    op: str
    left: ExprNode
    right: ExprNode


@dataclass(frozen=True)
class KwArgNode(ExprNode):
    key: str
    value: ExprNode


@dataclass(frozen=True)
class CallNode(ExprNode):
    name: str
    args: tuple[ExprNode, ...]


class FastExprSyntaxError(ValueError):
    def __init__(self, message: str, position: int) -> None:
        super().__init__(message)
        self.position = position


class _FastExprParser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens: list[tuple[str, str, int, int]] = []
        for match in _TOKEN_RE.finditer(text):
            kind = match.lastgroup or "BAD"
            val = match.group(kind)
            if kind == "BAD":
                raise FastExprSyntaxError(
                    f"Unexpected character '{val}' at offset {match.start()}",
                    match.start(),
                )
            self.tokens.append((kind, val, match.start(kind), match.end(kind)))
        self.pos = 0

    def _peek(self) -> tuple[str, str, int, int] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> tuple[str, str, int, int]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> ExprNode:
        if not self.tokens:
            raise FastExprSyntaxError("Empty expression", 0)
        node = self._parse_logic()
        if self._peek() is not None:
            _, val, start, _ = self._peek()  # type: ignore[misc]
            raise FastExprSyntaxError(f"Unexpected token '{val}' at offset {start}", start)
        return node

    def _parse_logic(self) -> ExprNode:
        left = self._parse_cmp()
        while (tok := self._peek()) is not None and tok[1] in {"&&", "||"}:
            _, op, _, _ = self._consume()
            right = self._parse_cmp()
            left = BinaryNode(left.start, right.end, op, left, right)
        return left

    def _parse_cmp(self) -> ExprNode:
        left = self._parse_add()
        while (tok := self._peek()) is not None and tok[1] in {"==", "!=", "<", "<=", ">", ">="}:
            _, op, _, _ = self._consume()
            right = self._parse_add()
            left = BinaryNode(left.start, right.end, op, left, right)
        return left

    def _parse_add(self) -> ExprNode:
        left = self._parse_mul()
        while (tok := self._peek()) is not None and tok[1] in {"+", "-"}:
            _, op, _, _ = self._consume()
            right = self._parse_mul()
            left = BinaryNode(left.start, right.end, op, left, right)
        return left

    def _parse_mul(self) -> ExprNode:
        left = self._parse_unary()
        while (tok := self._peek()) is not None and tok[1] in {"*", "/"}:
            _, op, _, _ = self._consume()
            right = self._parse_unary()
            left = BinaryNode(left.start, right.end, op, left, right)
        return left

    def _parse_unary(self) -> ExprNode:
        tok = self._peek()
        if tok is not None and tok[1] in {"-", "+", "!"}:
            _, op, start, _ = self._consume()
            operand = self._parse_unary()
            return UnaryNode(start, operand.end, op, operand)
        return self._parse_primary()

    def _parse_primary(self) -> ExprNode:
        tok = self._peek()
        if tok is None:
            raise FastExprSyntaxError("Unexpected end of expression", len(self.text))
        kind, val, start, end = tok
        if kind == "NUM":
            self._consume()
            return NumberNode(start, end, float(val), val)
        if val == "(":
            self._consume()
            inner = self._parse_logic()
            close_tok = self._peek()
            if close_tok is None or close_tok[1] != ")":
                raise FastExprSyntaxError("Missing closing parenthesis ')'", start)
            _, _, _, c_end = self._consume()
            return type(inner)(**{**inner.__dict__, "start": start, "end": c_end})
        if kind == "ID":
            self._consume()
            nxt = self._peek()
            if nxt is not None and nxt[1] == "(":
                self._consume()
                args: list[ExprNode] = []
                if (after := self._peek()) is not None and after[1] != ")":
                    while True:
                        arg_tok = self._peek()
                        if (
                            arg_tok is not None
                            and arg_tok[0] == "ID"
                            and self.pos + 1 < len(self.tokens)
                            and self.tokens[self.pos + 1][1] == "="
                        ):
                            _, kname, kstart, _ = self._consume()
                            self._consume()  # '='
                            val_node = self._parse_logic()
                            args.append(KwArgNode(kstart, val_node.end, kname, val_node))
                        else:
                            args.append(self._parse_logic())
                        comma = self._peek()
                        if comma is not None and comma[1] == ",":
                            self._consume()
                            continue
                        break
                close_tok = self._peek()
                if close_tok is None or close_tok[1] != ")":
                    raise FastExprSyntaxError(f"Unclosed call '{val}('", start)
                _, _, _, c_end = self._consume()
                return CallNode(start, c_end, val, tuple(args))
            return IdentNode(start, end, val)
        raise FastExprSyntaxError(f"Unexpected token '{val}' at offset {start}", start)


def parse_fastexpr(expression: str) -> ExprNode:
    """Parse a FastExpr string into a typed AST with character offsets."""
    return _FastExprParser(expression).parse()


def _ast_node_count(node: ExprNode) -> int:
    if isinstance(node, UnaryNode):
        return 1 + _ast_node_count(node.operand)
    if isinstance(node, BinaryNode):
        return 1 + _ast_node_count(node.left) + _ast_node_count(node.right)
    if isinstance(node, KwArgNode):
        return 1 + _ast_node_count(node.value)
    if isinstance(node, CallNode):
        return 1 + sum(_ast_node_count(a) for a in node.args)
    return 1


def canonicalize_ast(node: ExprNode, *, sign_invariant: bool = False) -> str:
    """Render an ExprNode into a deterministic canonical string."""
    if isinstance(node, NumberNode):
        return str(int(node.value)) if node.value.is_integer() else f"{node.value:.8g}"
    if isinstance(node, IdentNode):
        return node.name
    if isinstance(node, KwArgNode):
        return f"{node.key}={canonicalize_ast(node.value, sign_invariant=sign_invariant)}"
    if isinstance(node, UnaryNode):
        if sign_invariant and node.op == "-":
            return canonicalize_ast(node.operand, sign_invariant=True)
        return f"{node.op}({canonicalize_ast(node.operand, sign_invariant=sign_invariant)})"
    if isinstance(node, BinaryNode):
        l_s = canonicalize_ast(node.left, sign_invariant=sign_invariant)
        r_s = canonicalize_ast(node.right, sign_invariant=sign_invariant)
        if node.op in {"+", "*"}:
            a, b = sorted((l_s, r_s))
            return f"({a} {node.op} {b})"
        return f"({l_s} {node.op} {r_s})"
    if isinstance(node, CallNode):
        if sign_invariant and node.name == "reverse" and len(node.args) == 1:
            return canonicalize_ast(node.args[0], sign_invariant=True)
        if (
            sign_invariant
            and node.name == "multiply"
            and len(node.args) == 2
            and any(
                (isinstance(a, NumberNode) and a.value == -1.0)
                or (
                    isinstance(a, UnaryNode)
                    and a.op == "-"
                    and isinstance(a.operand, NumberNode)
                    and a.operand.value == 1.0
                )
                for a in node.args
            )
        ):
            other = (
                node.args[1]
                if isinstance(node.args[0], (NumberNode, UnaryNode))
                else node.args[0]
            )
            return canonicalize_ast(other, sign_invariant=True)
        rendered_args = [canonicalize_ast(a, sign_invariant=sign_invariant) for a in node.args]
        if node.name in {"add", "multiply"} and not any(
            isinstance(a, KwArgNode) for a in node.args
        ):
            rendered_args = sorted(rendered_args)
        return f"{node.name}({', '.join(rendered_args)})"
    return ""


def canonicalize_expression(expression: str, *, sign_invariant: bool = False) -> str:
    """Deterministically canonicalize a FastExpr expression (falls back to whitespace norm)."""
    try:
        ast = parse_fastexpr(expression)
        return canonicalize_ast(ast, sign_invariant=sign_invariant)
    except FastExprSyntaxError:
        return re.sub(r"\s+", " ", expression.strip())


def _is_guarded_denominator(node: ExprNode) -> bool:
    if isinstance(node, NumberNode):
        return abs(node.value) > 0.0
    if isinstance(node, CallNode):
        return node.name in {"max", "abs"} or node.name.startswith("ts_std")
    return False


def _infer_and_check_ast(
    node: ExprNode,
    *,
    field_by_id: dict[str, Any],
    issues: list[ValidationIssue],
    non_group_fields_seen: set[str],
) -> str:
    """Recursively infer expression type and detect mathematical/domain/causality defects."""
    if isinstance(node, NumberNode):
        return "SCALAR"
    if isinstance(node, IdentNode):
        if node.name.lower() in _STANDARD_GROUPS:
            return "GROUP"
        if node.name.lower() in {"true", "false"}:
            return "BOOL"
        f_meta = field_by_id.get(node.name)
        if f_meta is not None:
            ftype = str(f_meta.data_type).upper()
            if ftype != "GROUP":
                non_group_fields_seen.add(node.name)
            return ftype
        return "UNKNOWN"
    if isinstance(node, KwArgNode):
        return _infer_and_check_ast(
            node.value,
            field_by_id=field_by_id,
            issues=issues,
            non_group_fields_seen=non_group_fields_seen,
        )
    if isinstance(node, UnaryNode):
        return _infer_and_check_ast(
            node.operand,
            field_by_id=field_by_id,
            issues=issues,
            non_group_fields_seen=non_group_fields_seen,
        )
    if isinstance(node, BinaryNode):
        lt = _infer_and_check_ast(
            node.left,
            field_by_id=field_by_id,
            issues=issues,
            non_group_fields_seen=non_group_fields_seen,
        )
        rt = _infer_and_check_ast(
            node.right,
            field_by_id=field_by_id,
            issues=issues,
            non_group_fields_seen=non_group_fields_seen,
        )
        lc = canonicalize_ast(node.left)
        rc = canonicalize_ast(node.right)
        if node.op in {"-", "/"} and lc == rc:
            issues.append(
                ValidationIssue(
                    "DEGENERATE_EXPRESSION",
                    f"Degenerate self-{node.op} expression '{lc} {node.op} {rc}' cancels out.",
                    location=(node.start, node.end),
                )
            )
        if node.op == "/" and not _is_guarded_denominator(node.right):
            issues.append(
                ValidationIssue(
                    "UNGUARDED_DENOMINATOR",
                    "Division must guard its denominator with max() or abs().",
                    location=(node.right.start, node.right.end),
                )
            )
        if lt == "VECTOR" or rt == "VECTOR":
            issues.append(
                ValidationIssue(
                    "VECTOR_NEEDS_REDUCER",
                    "VECTOR operand used directly in binary operation without vec_* reducer.",
                    location=(node.start, node.end),
                    expected_type="MATRIX",
                    observed_type="VECTOR",
                )
            )
        return "MATRIX" if ("MATRIX" in (lt, rt)) else "SCALAR"
    if isinstance(node, CallNode):
        pos_args = [a for a in node.args if not isinstance(a, KwArgNode)]
        arg_types = [
            _infer_and_check_ast(
                a,
                field_by_id=field_by_id,
                issues=issues,
                non_group_fields_seen=non_group_fields_seen,
            )
            for a in node.args
        ]
        if node.name == "divide" and len(pos_args) >= 2:
            lc = canonicalize_ast(pos_args[0])
            rc = canonicalize_ast(pos_args[1])
            if lc == rc:
                issues.append(
                    ValidationIssue(
                        "DEGENERATE_EXPRESSION",
                        f"Degenerate divide({lc}, {rc}) always evaluates to 1 or NaN.",
                        location=(node.start, node.end),
                    )
                )
            if not _is_guarded_denominator(pos_args[1]):
                issues.append(
                    ValidationIssue(
                        "UNGUARDED_DENOMINATOR",
                        "divide() denominator must be guarded with max() or abs().",
                        location=(pos_args[1].start, pos_args[1].end),
                    )
                )
        if node.name == "subtract" and len(pos_args) >= 2:
            if canonicalize_ast(pos_args[0]) == canonicalize_ast(pos_args[1]):
                issues.append(
                    ValidationIssue(
                        "DEGENERATE_EXPRESSION",
                        "Degenerate subtract(X, X) always evaluates to 0.",
                        location=(node.start, node.end),
                    )
                )
        if node.name in {"log", "ln", "sqrt"} and len(pos_args) >= 1:
            a0 = pos_args[0]
            neg_lit = isinstance(a0, UnaryNode) and a0.op == "-"
            zero_or_neg = isinstance(a0, NumberNode) and (
                a0.value <= 0.0 if node.name in {"log", "ln"} else a0.value < 0.0
            )
            if neg_lit or zero_or_neg:
                issues.append(
                    ValidationIssue(
                        "INVALID_MATH_DOMAIN",
                        f"'{node.name}()' received non-positive/negative literal argument.",
                        location=(a0.start, a0.end),
                        expected_type="POSITIVE_REAL",
                        observed_type="NON_POSITIVE_LITERAL",
                    )
                )
        if (
            node.name in {"rank", "zscore"}
            and len(pos_args) == 1
            and isinstance(pos_args[0], CallNode)
        ):
            inner = pos_args[0]
            if inner.name == node.name:
                issues.append(
                    ValidationIssue(
                        "REDUNDANT_TRANSFORM",
                        f"Redundant nested {node.name}({inner.name}(...)).",
                        severity="WARN",
                        location=(node.start, node.end),
                    )
                )
        if node.name.startswith("ts_") and len(pos_args) >= 2:
            w_arg = pos_args[-1]
            if isinstance(w_arg, UnaryNode) and w_arg.op == "-":
                issues.append(
                    ValidationIssue(
                        "TEMPORAL_CAUSALITY_VIOLATION",
                        f"Negative time-series window in '{node.name}()' implies look-ahead.",
                        location=(w_arg.start, w_arg.end),
                        expected_type="POSITIVE_INT",
                        observed_type="NEGATIVE_INT",
                    )
                )
        if node.name.startswith("vec_"):
            return "MATRIX"
        if node.name in {"bucket", "densify", "group_cartesian_product"}:
            return "GROUP"
        return "MATRIX" if "MATRIX" in arg_types else "SCALAR"
    return "UNKNOWN"


def validate_idea(
    idea: AlphaIdea,
    context: SanitizedResearchContext,
    thresholds: dict[str, Any],
    *,
    ignore_used_fields: bool = False,
) -> ValidationResult:
    """Validate expression structure, types, and unit safety against live catalogs."""
    issues: list[ValidationIssue] = []
    expression = idea.expression
    field_by_id = {field.field_id: field for field in context.catalog_fields}
    allowed_field_ids = set(field_by_id)
    allowed_operator_names = {operator.name for operator in context.operator_catalog}
    used_fields = _field_ids_in_expression(expression, allowed_field_ids)
    called_operators = _call_names(expression)
    operators_count = len(called_operators)
    nesting = _nesting_depth(expression)
    windows = _time_series_windows(expression)
    listed_fields = set(idea.fields)

    if not _balanced_parentheses(expression):
        issues.append(
            ValidationIssue("UNBALANCED_PARENTHESES", "Expression has unbalanced parentheses.")
        )

    unknown_fields = listed_fields - allowed_field_ids
    if unknown_fields:
        issues.append(
            ValidationIssue("UNKNOWN_FIELD", "Candidate lists field IDs absent from the catalog.")
        )
    missing_expression_fields = listed_fields - used_fields
    if missing_expression_fields:
        issues.append(
            ValidationIssue(
                "FIELD_NOT_IN_EXPRESSION",
                "A listed candidate field does not appear in the expression.",
            )
        )
    unlisted_expression_fields = used_fields - listed_fields
    if unlisted_expression_fields:
        issues.append(
            ValidationIssue(
                "UNLISTED_FIELD",
                "The expression uses a catalog field absent from the candidate field list.",
            )
        )
    unknown_operators = set(called_operators) - allowed_operator_names
    if unknown_operators:
        issues.append(
            ValidationIssue(
                "UNKNOWN_OPERATOR", "Expression calls an operator absent from the catalog."
            )
        )
    if not ignore_used_fields:
        reused = listed_fields & set(context.used_field_ids)
        if reused:
            issues.append(
                ValidationIssue(
                    "DUPLICATE_FIELD_FAMILY", "Candidate reuses a field marked as already used."
                )
            )

    # Data-type checks: VECTOR vs MATRIX vs GROUP
    vec_calls = _iter_function_calls(expression)
    vec_wrapped_fields: set[str] = set()
    for op_name, args in vec_calls:
        if op_name.startswith("vec_"):
            for arg in args:
                fid = _field_ids_in_expression(arg, allowed_field_ids)
                vec_wrapped_fields.update(fid)
                for f in fid:
                    ftype = field_by_id[f].data_type.upper()
                    if ftype == "MATRIX":
                        issues.append(
                            ValidationIssue(
                                "VECTOR_OP_ON_MATRIX",
                                f"Vector operator '{op_name}' cannot wrap MATRIX field '{f}'.",
                            )
                        )
        elif op_name in _GROUP_OPS and len(args) >= 2:
            group_arg = args[-1].split("=")[-1].strip()
            # Skip keyword args like constantCheck=False if passed after group
            positional = [a for a in args if "=" not in a]
            if len(positional) >= 2:
                group_arg = (
                    positional[1].strip()
                    if op_name != "group_mean"
                    else positional[2].strip()
                    if len(positional) >= 3
                    else positional[1].strip()
                )
                group_fields = _field_ids_in_expression(group_arg, allowed_field_ids)
                valid_group_field = any(
                    field_by_id[f].data_type.upper() == "GROUP" for f in group_fields
                )
                valid_group_expr = (
                    group_arg.lower() in _STANDARD_GROUPS
                    or group_arg.startswith(("bucket(", "densify(", "group_cartesian_product("))
                    or valid_group_field
                )
                if not valid_group_expr:
                    issues.append(
                        ValidationIssue(
                            "INVALID_GROUP_ARG",
                            f"Group operator '{op_name}' has invalid group argument '{group_arg}'.",
                        )
                    )
        elif op_name in {"add", "subtract"}:
            positional = [a for a in args if "=" not in a]
            if len(positional) >= 2:
                raw_fields = [_is_bare_or_vec_field(a, allowed_field_ids) for a in positional]
                distinct_raw = {f for f in raw_fields if f is not None}
                if len(distinct_raw) >= 2 and not all(_is_unitless_expr(a) for a in positional):
                    issues.append(
                        ValidationIssue(
                            "UNNORMALIZED_BINARY_OP",
                            f"'{op_name}' combines distinct raw fields without rank()/zscore(); "
                            "wrap operands first to avoid Incompatible unit errors.",
                        )
                    )

    for fid in used_fields:
        ftype = field_by_id[fid].data_type.upper()
        if ftype == "VECTOR":
            # Ensure every occurrence of fid is inside a vec_* call
            stripped_vec = re.sub(
                r"\b(?:" + "|".join(_VECTOR_REDUCER_OPS) + r")\s*\([^()]*\)",
                "",
                expression,
            )
            if _field_ids_in_expression(stripped_vec, {fid}):
                issues.append(
                    ValidationIssue(
                        "VECTOR_NEEDS_REDUCER",
                        f"VECTOR field '{fid}' must be reduced with vec_avg() or vec_sum().",
                    )
                )

    search_thresholds = thresholds["search"]
    global_gates = search_thresholds["global"]
    category = idea.category_target.lower()
    category_gates = search_thresholds.get(category, {})
    max_fields = int(category_gates.get("max_fields", global_gates["max_fields"]))
    if len(listed_fields) > max_fields:
        issues.append(
            ValidationIssue("FIELD_COUNT", f"Candidate exceeds the {max_fields}-field limit.")
        )
    operator_limit = min(
        int(category_gates.get("max_operators", global_gates["max_operators"])),
        int(global_gates["max_operators"]),
    )
    if operators_count > operator_limit:
        issues.append(
            ValidationIssue(
                "OPERATOR_COUNT", f"Expression exceeds the {operator_limit}-operator limit."
            )
        )
    if nesting > int(global_gates["max_nesting"]):
        issues.append(
            ValidationIssue("NESTING_DEPTH", "Expression exceeds the maximum nesting depth.")
        )

    coverage_min = float(thresholds["catalog"]["min_field_coverage"])
    for field_id in listed_fields & allowed_field_ids:
        coverage = field_by_id[field_id].coverage
        if coverage is None or float(coverage) < coverage_min:
            issues.append(
                ValidationIssue(
                    "LOW_FIELD_COVERAGE", f"Field {field_id} is below the catalog coverage gate."
                )
            )
    if category == "atom":
        subcategories = {
            field_by_id[field].subcategory for field in listed_fields if field in field_by_id
        }
        if len(subcategories) > 1 or (subcategories and "" in subcategories):
            issues.append(
                ValidationIssue(
                    "ATOM_SUBCATEGORY", "Atom fields must share one known dataset subcategory."
                )
            )

    if re.search(r"\b(?:19|20|21)\d{2}\b", expression):
        issues.append(
            ValidationIssue("HARDCODED_YEAR", "Expression contains a hard-coded calendar year.")
        )
    if any(window <= 2 for window in windows):
        issues.append(
            ValidationIssue("WINDOW_TOO_SHORT", "Time-series windows of 2 or less are forbidden.")
        )
    invalid_windows = [window for window in windows if window % 5 != 0 and window % 21 != 0]
    if invalid_windows:
        issues.append(
            ValidationIssue(
                "WINDOW_NOT_STANDARD", "Time-series windows must be multiples of 5 or 21."
            )
        )
    ast_node_count = 0
    canonical_expr = ""
    try:
        ast_root = parse_fastexpr(expression)
        ast_node_count = _ast_node_count(ast_root)
        canonical_expr = canonicalize_ast(ast_root)
        non_group_seen: set[str] = set()
        _infer_and_check_ast(
            ast_root,
            field_by_id=field_by_id,
            issues=issues,
            non_group_fields_seen=non_group_seen,
        )
        if not non_group_seen and allowed_field_ids:
            issues.append(
                ValidationIssue(
                    "CONSTANT_EXPRESSION",
                    "Expression contains no non-group data fields and is constant/degenerate.",
                )
            )
    except FastExprSyntaxError as exc:
        issues.append(
            ValidationIssue(
                "SYNTAX_ERROR",
                str(exc),
                location=(exc.position, exc.position + 1),
            )
        )

    return ValidationResult(
        passed=not any(i.severity == "FAIL" for i in issues),
        issues=issues,
        operator_count=operators_count,
        field_count=len(listed_fields),
        nesting_depth=nesting,
        window_lengths=windows,
        ast_node_count=ast_node_count,
        canonical_expression=canonical_expr,
    )


def auto_repair_idea(
    idea: AlphaIdea,
    context: SanitizedResearchContext,
    thresholds: dict[str, Any],
    *,
    ignore_used_fields: bool = False,
) -> AlphaIdea | None:
    """Repair mechanical FastExpr type, unit, or group-arg slips before simulation."""
    field_by_id = {f.field_id: f for f in context.catalog_fields}
    allowed_ops = {op.name for op in context.operator_catalog}
    expr = idea.expression

    # 1. Simplify redundant rank(zscore(x)) -> rank(x) to save operator budget.
    expr = re.sub(r"\brank\s*\(\s*zscore\s*\(([^()]+)\)\s*\)", r"rank(\1)", expr)

    # 2. Remove vec_* wrappers erroneously applied to MATRIX fields.
    for fid, field in field_by_id.items():
        if field.data_type.upper() == "MATRIX":
            expr = re.sub(
                rf"\bvec_[a-z0-9_]+\(\s*({re.escape(fid)})\s*\)",
                r"\1",
                expr,
            )

    # 2. Wrap bare VECTOR fields in vec_avg(...) when not already inside a vec_* reducer.
    if "vec_avg" in allowed_ops:
        for fid, field in field_by_id.items():
            if field.data_type.upper() == "VECTOR":
                pattern = (
                    rf"(?<!vec_avg\()(?<!vec_sum\()(?<!vec_max\()(?<!vec_min\()"
                    rf"(?<!vec_stddev\()(?<!vec_count\()(?<!vec_ir\()(?<!vec_norm\()"
                    rf"(?<![A-Za-z0-9_]){re.escape(fid)}(?![A-Za-z0-9_])"
                )
                expr = re.sub(pattern, f"vec_avg({fid})", expr)

    # 3. Normalize raw fields inside add/subtract if rank is available.
    if "rank" in allowed_ops:
        for op_name in ("add", "subtract"):
            for name, args in _iter_function_calls(expr):
                if name != op_name or len(args) < 2:
                    continue
                positional = [a for a in args if "=" not in a]
                if len(positional) < 2:
                    continue
                new_args = []
                changed = False
                for arg in args:
                    if "=" not in arg:
                        raw_fid = _is_bare_or_vec_field(arg, set(field_by_id))
                        if raw_fid is not None and not _is_unitless_expr(arg):
                            new_args.append(f"rank({arg.strip()})")
                            changed = True
                            continue
                    new_args.append(arg)
                if changed:
                    old_call = f"{op_name}({', '.join(args)})"
                    new_call = f"{op_name}({', '.join(new_args)})"
                    if old_call in expr:
                        expr = expr.replace(old_call, new_call, 1)

    # 4. Fix invalid group arguments in group_* operators to 'subindustry'.
    for op_name, args in _iter_function_calls(expr):
        if op_name in _GROUP_OPS and len(args) >= 2:
            positional = [a for a in args if "=" not in a]
            g_idx = 2 if (op_name == "group_mean" and len(positional) >= 3) else 1
            if g_idx < len(positional):
                g_arg = positional[g_idx].strip()
                g_fields = _field_ids_in_expression(g_arg, set(field_by_id))
                valid_gf = any(field_by_id[f].data_type.upper() == "GROUP" for f in g_fields)
                valid = (
                    g_arg.lower() in _STANDARD_GROUPS
                    or g_arg.startswith(("bucket(", "densify(", "group_cartesian_product("))
                    or valid_gf
                )
                if not valid:
                    old_call = f"{op_name}({', '.join(args)})"
                    repaired_args = list(args)
                    pos_seen = 0
                    for idx, item in enumerate(repaired_args):
                        if "=" not in item:
                            if pos_seen == g_idx:
                                repaired_args[idx] = "subindustry"
                                break
                            pos_seen += 1
                    new_call = f"{op_name}({', '.join(repaired_args)})"
                    if old_call in expr:
                        expr = expr.replace(old_call, new_call, 1)

    if set(idea.fields) - set(field_by_id):
        return None
    used_fields = sorted(_field_ids_in_expression(expr, set(field_by_id)))
    if not used_fields or len(used_fields) > 4:
        return None
    data = idea.model_dump(by_alias=True)
    data["expression"] = expr
    data["fields"] = used_fields
    try:
        repaired = AlphaIdea.model_validate(data)
    except Exception:
        return None
    if validate_idea(repaired, context, thresholds, ignore_used_fields=ignore_used_fields).passed:
        return repaired
    return None


def evaluate_gates(
    metrics: dict[str, float | None],
    category: str,
    thresholds: dict[str, Any],
    *,
    platform_checks: dict[str, bool | None] | None = None,
    family_trial_count: int = 0,
) -> list[GateResult]:
    """Apply user-configured numeric gates without filling missing metrics by estimation."""
    category_key = category.lower()
    search_thresholds = thresholds["search"]
    category_gates = search_thresholds.get(category_key) or search_thresholds["regular"]
    global_gates = search_thresholds["global"]
    robustness = search_thresholds.get("robustness", {})
    checks: list[GateResult] = []

    mt_count = int(robustness.get("multiple_testing_trial_count", 10))
    mt_premium = float(robustness.get("multiple_testing_sharpe_premium", 0.15))
    sharpe_premium = mt_premium if family_trial_count >= mt_count else 0.0

    def compare(
        code: str,
        metric: str,
        threshold: float,
        relation: str,
        message: str,
        *,
        hard_gate: bool = True,
    ) -> None:
        actual = metrics.get(metric)
        if actual is None:
            checks.append(
                GateResult(code, None, None, threshold, f"{message}: N/A from API.", hard_gate)
            )
            return
        if relation == "min":
            passed = actual >= threshold
        elif relation == "lt":
            passed = actual < threshold
        else:
            passed = actual <= threshold
        checks.append(GateResult(code, passed, actual, threshold, message, hard_gate))

    if category_key == "powerpool":
        pp_corr_max = float(category_gates["self_correlation_max"])
        compare(
            "SHARPE",
            "sharpe",
            round(float(category_gates["sharpe_min"]) + sharpe_premium, 4),
            "min",
            "PowerPool Sharpe",
        )
        platform_pp_check = (platform_checks or {}).get("power_pool_correlation_check")
        if metrics.get("self_correlation") is None and platform_pp_check is not None:
            checks.append(
                GateResult(
                    "SELF_CORRELATION",
                    platform_pp_check,
                    "PASS (limit 0.50)" if platform_pp_check else "FAIL (limit 0.50)",
                    pp_corr_max,
                    "PowerPool correlation platform check",
                )
            )
        else:
            compare(
                "SELF_CORRELATION",
                "self_correlation",
                pp_corr_max,
                "lt",
                "PowerPool self-correlation",
            )
    else:
        compare(
            "SHARPE",
            "sharpe",
            round(float(category_gates["sharpe_min"]) + sharpe_premium, 4),
            "min",
            "Sharpe",
        )
        compare("FITNESS", "fitness", float(category_gates["fitness_min"]), "min", "Fitness")
        compare(
            "SELF_CORRELATION",
            "self_correlation",
            float(category_gates["self_correlation_max"]),
            "lt",
            "Self-correlation",
        )
        compare(
            "PRODUCTION_CORRELATION",
            "production_correlation",
            float(category_gates["production_correlation_max"]),
            "lt",
            "Production correlation",
        )
        compare(
            "PRODUCTION_PLATFORM_CAP",
            "production_correlation",
            float(category_gates["platform_production_correlation_cap"]),
            "lt",
            "Platform production-correlation cap",
        )

    compare(
        "TURNOVER_FLOOR", "turnover", float(global_gates["turnover_min"]), "min", "Turnover floor"
    )
    compare(
        "TURNOVER_TARGET",
        "turnover",
        float(global_gates["turnover_target_max"]),
        "lt",
        "Turnover target",
        hard_gate=False,
    )
    compare(
        "TURNOVER_CAP",
        "turnover",
        float(global_gates["turnover_hard_cap"]),
        "lt",
        "Turnover hard cap",
    )
    compare(
        "MARGIN", "margin", float(global_gates["margin_min_bps"]), "min", "Margin in basis points"
    )
    compare(
        "SINGLE_YEAR_PNL_SHARE",
        "max_single_year_pnl_share",
        float(global_gates["max_single_year_pnl_share"]),
        "max",
        "Maximum single-year PnL share",
    )

    sharpe_val = metrics.get("sharpe")
    sub_sharpe = metrics.get("sub_universe_sharpe")
    ratio_min = float(global_gates.get("sub_universe_sharpe_ratio_min", 0.70))
    platform_sub_check = (platform_checks or {}).get("sub_universe_sharpe_check")
    if sharpe_val is not None and sharpe_val > 0 and sub_sharpe is not None:
        ratio = round(sub_sharpe / sharpe_val, 4)
        checks.append(
            GateResult(
                "SUB_UNIVERSE_SHARPE_RATIO",
                ratio >= ratio_min,
                ratio,
                ratio_min,
                "Sub-universe Sharpe / full Sharpe ratio",
                hard_gate=(platform_sub_check is None),
            )
        )

    if metrics.get("recent_sharpe") is not None:
        compare(
            "RECENT_PERIOD_SHARPE",
            "recent_sharpe",
            float(robustness.get("is_half_sharpe_min", 1.2)),
            "min",
            "Recent-period Sharpe",
            hard_gate=False,
        )

    for code, metric_name in (
        ("SUB_UNIVERSE_SHARPE", "sub_universe_sharpe_check"),
        ("IS_LADDER", "is_ladder_check"),
        ("CONCENTRATED_WEIGHT", "concentrated_weight_check"),
    ):
        if metric_name == "is_ladder_check" and category_key in {"atom", "powerpool"}:
            checks.append(
                GateResult(
                    code,
                    None,
                    "EXEMPT",
                    None,
                    f"{category_key.title()} is exempt from IS Ladder Sharpe.",
                    hard_gate=False,
                )
            )
            continue
        passed = (platform_checks or {}).get(metric_name)
        checks.append(
            GateResult(
                code,
                passed,
                None,
                None,
                "Platform check" if passed is not None else "Platform check: N/A.",
            )
        )
    return checks
