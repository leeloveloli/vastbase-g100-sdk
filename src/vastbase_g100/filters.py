from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
from typing import Any, Callable

from .errors import VastbaseValidationError
from .sql import quote_ident


@dataclass(frozen=True)
class Token:
    kind: str
    value: Any
    position: int


@dataclass(frozen=True)
class ValueExpression:
    sql: str | None = None
    params: tuple[Any, ...] = ()
    field: str | None = None
    literal: Any | None = None
    has_literal: bool = False


KEYWORDS = {
    "and": "AND",
    "or": "OR",
    "not": "NOT",
    "in": "IN",
    "like": "LIKE",
    "true": "TRUE",
    "false": "FALSE",
    "null": "NULL",
}

TEXT_MATCH_FUNCTIONS = {"TEXT_MATCH", "PHRASE_MATCH"}


FieldResolver = Callable[[str, Any | None, str | None], tuple[str, list[Any], Callable[[Any], Any]]]


def compile_filter(
    expression: str | None,
    *,
    static_fields: Iterable[str] | None = None,
    dynamic_field_name: str | None = None,
) -> tuple[str, tuple[Any, ...]]:
    """Compile a Milvus-style boolean expression subset to parameterized SQL."""
    if expression is None or not expression.strip():
        return "", ()
    parser = FilterParser(tokenize(expression), static_fields=static_fields, dynamic_field_name=dynamic_field_name)
    sql, params = parser.parse()
    return sql, tuple(params)


def tokenize(expression: str) -> list[Token]:
    tokens: list[Token] = []
    index = 0
    length = len(expression)
    while index < length:
        char = expression[index]
        if char.isspace():
            index += 1
            continue
        if char in "(),[]":
            tokens.append(Token(char, char, index))
            index += 1
            continue
        if char in {"+", "*", "/", "%"}:
            tokens.append(Token("ARITH", char, index))
            index += 1
            continue
        if char == "-":
            if index + 1 < length and expression[index + 1].isdigit():
                value, index = read_number(expression, index)
                tokens.append(Token("VALUE", value, index))
            else:
                tokens.append(Token("ARITH", char, index))
                index += 1
            continue
        if char in "<>!=":
            start = index
            if index + 1 < length and expression[index : index + 2] in {"==", "!=", ">=", "<=", "<>"}:
                tokens.append(Token("OP", expression[index : index + 2], start))
                index += 2
            elif char in "<>":
                tokens.append(Token("OP", char, start))
                index += 1
            else:
                raise VastbaseValidationError(f"unexpected token at position {start}: {char!r}")
            continue
        if char == "=":
            tokens.append(Token("OP", "=", index))
            index += 1
            continue
        if char in {"'", '"'}:
            value, index = read_string(expression, index)
            tokens.append(Token("VALUE", value, index))
            continue
        if char.isdigit():
            value, index = read_number(expression, index)
            tokens.append(Token("VALUE", value, index))
            continue
        if char.isalpha() or char in {"_", "$"}:
            value, index = read_identifier(expression, index)
            keyword = KEYWORDS.get(value.lower())
            if keyword:
                if keyword == "TRUE":
                    tokens.append(Token("VALUE", True, index))
                elif keyword == "FALSE":
                    tokens.append(Token("VALUE", False, index))
                elif keyword == "NULL":
                    tokens.append(Token("VALUE", None, index))
                else:
                    tokens.append(Token(keyword, value.lower(), index))
            else:
                tokens.append(Token("IDENT", value, index))
            continue
        raise VastbaseValidationError(f"unexpected token at position {index}: {char!r}")
    tokens.append(Token("EOF", None, length))
    return tokens


def read_string(expression: str, start: int) -> tuple[str, int]:
    quote = expression[start]
    index = start + 1
    chars: list[str] = []
    while index < len(expression):
        char = expression[index]
        if char == "\\" and index + 1 < len(expression):
            chars.append(expression[index + 1])
            index += 2
            continue
        if char == quote:
            return "".join(chars), index + 1
        chars.append(char)
        index += 1
    raise VastbaseValidationError(f"unterminated string starting at position {start}")


def read_number(expression: str, start: int) -> tuple[int | float, int]:
    index = start
    if expression[index] == "-":
        index += 1
    while index < len(expression) and expression[index].isdigit():
        index += 1
    if index < len(expression) and expression[index] == ".":
        index += 1
        if index >= len(expression) or not expression[index].isdigit():
            raise VastbaseValidationError(f"invalid number at position {start}")
        while index < len(expression) and expression[index].isdigit():
            index += 1
    if index < len(expression) and expression[index] in {"e", "E"}:
        index += 1
        if index < len(expression) and expression[index] in {"+", "-"}:
            index += 1
        if index >= len(expression) or not expression[index].isdigit():
            raise VastbaseValidationError(f"invalid number at position {start}")
        while index < len(expression) and expression[index].isdigit():
            index += 1
    text = expression[start:index]
    return (float(text) if any(marker in text for marker in ".eE") else int(text)), index


def read_identifier(expression: str, start: int) -> tuple[str, int]:
    index = start
    while index < len(expression) and (expression[index].isalnum() or expression[index] in {"_", ".", "$"}):
        index += 1
    value = expression[start:index]
    if ".." in value or value.endswith("."):
        raise VastbaseValidationError(f"invalid identifier at position {start}: {value!r}")
    return value, index


class FilterParser:
    def __init__(
        self,
        tokens: list[Token],
        *,
        static_fields: Iterable[str] | None = None,
        dynamic_field_name: str | None = None,
    ) -> None:
        self.tokens = tokens
        self.index = 0
        self.static_fields = set(static_fields) if static_fields is not None else None
        self.dynamic_field_name = dynamic_field_name

    def parse(self) -> tuple[str, list[Any]]:
        sql, params = self.parse_or()
        self.expect("EOF")
        return sql, params

    def parse_or(self) -> tuple[str, list[Any]]:
        sql, params = self.parse_and()
        while self.match("OR"):
            right_sql, right_params = self.parse_and()
            sql = f"({sql} OR {right_sql})"
            params.extend(right_params)
        return sql, params

    def parse_and(self) -> tuple[str, list[Any]]:
        sql, params = self.parse_not()
        while self.match("AND"):
            right_sql, right_params = self.parse_not()
            sql = f"({sql} AND {right_sql})"
            params.extend(right_params)
        return sql, params

    def parse_not(self) -> tuple[str, list[Any]]:
        if self.match("NOT"):
            sql, params = self.parse_not()
            return f"(NOT ({sql}))", params
        return self.parse_primary()

    def parse_primary(self) -> tuple[str, list[Any]]:
        if self.match("("):
            mark = self.index - 1
            try:
                self.index = mark
                return self.parse_predicate()
            except VastbaseValidationError:
                pass
            self.index = mark
            self.expect("(")
            sql, params = self.parse_or()
            self.expect(")")
            return f"({sql})", params
        return self.parse_predicate()

    def parse_predicate(self) -> tuple[str, list[Any]]:
        if (
            self.check("IDENT")
            and str(self.current().value).upper() in TEXT_MATCH_FUNCTIONS
            and self.index + 1 < len(self.tokens)
            and self.tokens[self.index + 1].kind == "("
        ):
            return self.parse_text_match()
        left = self.parse_arithmetic()
        return self.parse_predicate_after_left(left)

    def parse_text_match(self) -> tuple[str, list[Any]]:
        function_name = str(self.advance().value).upper()
        self.expect("(")
        field = self.expect("IDENT").value
        self.expect(",")
        query = self.expect("VALUE").value
        self.expect(")")
        if not isinstance(query, str):
            raise self.error(f"{function_name} requires a string query")
        column, column_params, _ = self.render_field(field, query, function_name)
        if function_name == "TEXT_MATCH":
            return f"{column} @~@ %s", column_params + [query]
        phrase = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return f"{column} ILIKE %s ESCAPE '\\\\'", column_params + [f"%{phrase}%"]

    def parse_predicate_after_left(self, left: ValueExpression) -> tuple[str, list[Any]]:
        if self.match("NOT"):
            if self.match("IN"):
                return self.parse_in(self.require_simple_field(left), negate=True)
            if self.match("LIKE"):
                return self.parse_like(self.require_simple_field(left), negate=True)
            raise self.error("expected IN or LIKE after NOT")
        if self.match("IN"):
            return self.parse_in(self.require_simple_field(left), negate=False)
        if self.match("LIKE"):
            return self.parse_like(self.require_simple_field(left), negate=False)

        operator = self.expect("OP").value
        value = self.expect("VALUE").value
        normalized = "=" if operator in {"=", "=="} else "!=" if operator == "<>" else operator
        if left.field is not None and left.sql is None:
            column, column_params, adapter = self.render_field(left.field, value, normalized)
        else:
            if value is None:
                raise self.error("NULL comparisons require a simple field")
            column, column_params = self.render_value_expression(left)
            adapter = lambda item: item
        if value is None:
            if normalized == "=":
                return f"{column} IS NULL", column_params
            if normalized == "!=":
                return f"{column} IS NOT NULL", column_params
            raise self.error("NULL can only be used with == or !=")
        return f"{column} {normalized} %s", column_params + [adapter(value)]

    def parse_arithmetic(self) -> ValueExpression:
        left = self.parse_term()
        while self.check("ARITH") and self.current().value in {"+", "-"}:
            operator = self.advance().value
            right = self.parse_term()
            left_sql, left_params = self.render_value_expression(left, numeric=True)
            right_sql, right_params = self.render_value_expression(right, numeric=True)
            left = ValueExpression(sql=f"({left_sql} {operator} {right_sql})", params=tuple(left_params + right_params))
        return left

    def parse_term(self) -> ValueExpression:
        left = self.parse_factor()
        while self.check("ARITH") and self.current().value in {"*", "/", "%"}:
            operator = self.advance().value
            right = self.parse_factor()
            left_sql, left_params = self.render_value_expression(left, numeric=True)
            right_sql, right_params = self.render_value_expression(right, numeric=True)
            left = ValueExpression(sql=f"({left_sql} {operator} {right_sql})", params=tuple(left_params + right_params))
        return left

    def parse_factor(self) -> ValueExpression:
        if self.match("("):
            expr = self.parse_arithmetic()
            self.expect(")")
            sql, params = self.render_value_expression(expr, numeric=True)
            return ValueExpression(sql=f"({sql})", params=tuple(params))
        if self.check("IDENT"):
            return ValueExpression(field=self.advance().value)
        if self.check("VALUE"):
            return ValueExpression(literal=self.advance().value, has_literal=True)
        raise self.error("expected field or literal")

    def require_simple_field(self, expr: ValueExpression) -> str:
        if expr.field is None or expr.sql is not None:
            raise self.error("IN and LIKE require a simple field")
        return expr.field

    def parse_in(self, field: str, *, negate: bool) -> tuple[str, list[Any]]:
        opener = self.current().kind
        if opener not in {"[", "("}:
            raise self.error("expected list after IN")
        self.advance()
        closer = "]" if opener == "[" else ")"
        values: list[Any] = []
        if not self.check(closer):
            while True:
                values.append(self.expect("VALUE").value)
                if not self.match(","):
                    break
        self.expect(closer)
        if not values:
            raise self.error("IN list cannot be empty")
        if any(value is None for value in values):
            raise self.error("IN list cannot contain NULL")
        column, column_params, adapter = self.render_field(field, None, "IN")
        placeholders = ", ".join(["%s"] * len(values))
        operator = "NOT IN" if negate else "IN"
        return f"{column} {operator} ({placeholders})", column_params + [adapter(value) for value in values]

    def parse_like(self, field: str, *, negate: bool) -> tuple[str, list[Any]]:
        value = self.expect("VALUE").value
        if not isinstance(value, str):
            raise self.error("LIKE requires a string literal")
        column, column_params, adapter = self.render_field(field, value, "LIKE")
        operator = "NOT LIKE" if negate else "LIKE"
        return f"{column} {operator} %s", column_params + [adapter(value)]

    def render_field(self, field: str, value: Any | None, operator: str | None) -> tuple[str, list[Any], Callable[[Any], Any]]:
        if field.startswith("$meta."):
            return self.render_dynamic_field(field[len("$meta.") :], value, operator)
        if self.dynamic_field_name and self.static_fields is not None and field not in self.static_fields:
            return self.render_dynamic_field(field, value, operator)
        return quote_ident(field), [], lambda item: item

    def render_value_expression(self, expr: ValueExpression, *, numeric: bool = False) -> tuple[str, list[Any]]:
        if expr.sql is not None:
            return expr.sql, list(expr.params)
        if expr.field is not None:
            if numeric:
                column, params, _ = self.render_field(expr.field, 0, ">")
            else:
                column, params, _ = self.render_field(expr.field, None, None)
            return column, params
        if expr.has_literal:
            if numeric and (expr.literal is None or isinstance(expr.literal, (bool, str))):
                raise self.error("arithmetic expressions require numeric literals")
            return "%s", [expr.literal]
        raise self.error("invalid expression")

    def render_dynamic_field(self, key: str, value: Any | None, operator: str | None) -> tuple[str, list[Any], Callable[[Any], Any]]:
        if not self.dynamic_field_name:
            raise self.error("dynamic field filters require a dynamic field column")
        path = self.dynamic_path(key)
        if len(path) == 1:
            expression = f"{quote_ident(self.dynamic_field_name)} ->> %s"
            params: list[Any] = [path[0]]
        else:
            expression = f"{quote_ident(self.dynamic_field_name)} #>> %s"
            params = [path]
        if isinstance(value, bool):
            return f"({expression})::boolean", params, lambda item: item
        if isinstance(value, (int, float)) and operator not in {"IN", "LIKE"}:
            return f"({expression})::double precision", params, lambda item: item
        return expression, params, dynamic_text_value

    def dynamic_path(self, key: str) -> list[str]:
        path = key.split(".")
        if not path or any(not part for part in path):
            raise self.error("dynamic field path cannot be empty")
        if any("\x00" in part for part in path):
            raise self.error("dynamic field path cannot contain NUL bytes")
        return path

    def match(self, kind: str) -> bool:
        if self.check(kind):
            self.advance()
            return True
        return False

    def expect(self, kind: str) -> Token:
        if not self.check(kind):
            raise self.error(f"expected {kind}")
        return self.advance()

    def check(self, kind: str) -> bool:
        return self.current().kind == kind

    def current(self) -> Token:
        return self.tokens[self.index]

    def advance(self) -> Token:
        token = self.current()
        if token.kind != "EOF":
            self.index += 1
        return token

    def error(self, message: str) -> VastbaseValidationError:
        token = self.current()
        return VastbaseValidationError(f"invalid filter near position {token.position}: {message}")


def dynamic_text_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
