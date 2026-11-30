"""Deterministic SQL -> TRC decompiler (for subagent training-data generation).

Converts SQL (e.g., Spider gold SQL) into a canonical TRC expression via
deterministic parse-tree transformation (research plan D2). No LLM is
involved. The output always stays inside the TRC grammar of
``trc_compiler/trc.lark`` so it can be compiled back with
:class:`~text2sql.compiler.trc_to_sql.TRCCompiler`.

Translation rules (SELECT only)
------------------------------
* ``SELECT <cols> FROM R``                      -> ``{ t | R(t) }``
* ``... WHERE c``                               -> ``{ t | R(t) AND ... }``
* ``... INNER JOIN S ON c``                     -> ``EXISTS b (S(b) AND ...)``
* ``WHERE EXISTS (SELECT ...)``                 -> ``EXISTS b (S(b) AND ...)``
* ``x IN (SELECT s FROM S ...)``                -> ``EXISTS b (S(b) AND b.s = x)``
* ``x IN (v1, v2)``                             -> ``(x = v1 OR x = v2 ...)``
* ``x BETWEEN a AND b``                         -> ``((x >= a) AND (x <= b))``
* ``x IS NULL`` / ``x IS NOT NULL``             -> ``x = NULL`` / ``x != NULL``

Unsupported constructs raise :class:`SQLToTRCError`: subqueries in FROM,
UNION, aggregation / GROUP BY / HAVING, LIMIT, LEFT / RIGHT / FULL joins,
and LIKE-style operators.  ORDER BY and DISTINCT are dropped because TRC
describes sets.  The SELECT list itself is only checked for aggregates --
the view produced from the TRC exposes the full range table, which is what
the view-mapping subagent needs.
"""

from __future__ import annotations

import itertools
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from .schemas import TRCExpression

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


class SQLToTRCError(Exception):
    """Raised when SQL cannot be represented in the supported TRC grammar."""


class SQLToTRCDecompiler:
    """
    Converts SQL (e.g., Spider gold SQL) into a canonical TRC expression
    via deterministic parse-tree transformation (research plan D2).

    This provides the view-mapping / TRC training supervision pairs for
    the view-creation subagent fine-tuning. No LLM is involved.
    """

    DIALECT: str = "sqlite"
    _FREE_VAR_CANDIDATES = ("t", "r", "x", "s", "u", "v", "q", "p", "y", "z")
    _JOIN_VAR_CANDIDATES = ("b", "c", "d", "e", "f", "g", "h", "i", "j", "k")

    def __init__(self, dialect: str = "sqlite") -> None:
        self.dialect = dialect

    def decompile(self, sql: str) -> TRCExpression:
        """Return the canonical TRC expression equivalent to ``sql``."""
        try:
            tree = sqlglot.parse_one(sql, read=self.dialect)
        except ParseError as exc:
            raise SQLToTRCError(f"unparseable SQL: {exc}") from exc
        if not isinstance(tree, exp.Select):
            raise SQLToTRCError(
                f"unsupported statement type {type(tree).__name__}; "
                "only SELECT is supported"
            )

        used = {
            i.name
            for i in tree.find_all(exp.Identifier)
            if getattr(i, "name", None)
        }
        translator = _SQLToTRCTranslator(used)
        formula, free_var = translator.translate_select(tree)
        return TRCExpression(text=f"{{ {free_var} | {formula} }}", free_vars=[free_var])

class _SQLToTRCTranslator:
    """One decompilation pass over a parsed SELECT tree (holds var naming)."""

    _FREE_VAR_CANDIDATES = ("t", "r", "x", "s", "u", "v", "q", "p", "y", "z")
    _JOIN_VAR_CANDIDATES = ("b", "c", "d", "e", "f", "g", "h", "i", "j", "k")

    def __init__(self, used: set[str]) -> None:
        self.used = set(used)
        self._suffix = itertools.count(1)

    # ------------------------------------------------------- variable names
    def _fresh_var(self, candidates: tuple[str, ...]) -> str:
        for i in range(100):
            for candidate in candidates:
                name = candidate if i == 0 else f"{candidate}{i}"
                if name not in self.used:
                    self.used.add(name)
                    return name
        raise SQLToTRCError("could not allocate a fresh tuple variable")

    def _fresh_free_var(self) -> str:
        return self._fresh_var(self._FREE_VAR_CANDIDATES)

    def _fresh_join_var(self) -> str:
        return self._fresh_var(self._JOIN_VAR_CANDIDATES)

    # --------------------------------------------------------------- misc
    @staticmethod
    def _alias_of(table: exp.Table) -> str | None:
        """Table alias as a plain string (works with TableAlias in sqlglot 30)."""
        alias = table.args.get("alias")
        if alias is None:
            return None
        if isinstance(alias, exp.TableAlias):
            alias = alias.this
        if isinstance(alias, exp.Identifier):
            return alias.name
        return str(alias)

    @staticmethod
    def _col_table(column: exp.Column) -> str | None:
        table = column.args.get("table")
        if isinstance(table, exp.Identifier):
            return table.name
        return table  # plain str | None

    @staticmethod
    def _check_identifier(name: str, what: str) -> None:
        if not _IDENT_RE.match(name):
            raise SQLToTRCError(f"{what} name {name!r} is not a valid TRC identifier")

    @staticmethod
    def _split_and(node: exp.Expression) -> list[exp.Expression]:
        """Split a top-level AND chain into conjunct expressions."""
        if isinstance(node, exp.Paren):
            return _SQLToTRCTranslator._split_and(node.this)
        if isinstance(node, exp.And):
            return (
                _SQLToTRCTranslator._split_and(node.left)
                + _SQLToTRCTranslator._split_and(node.right)
            )
        return [node]

    def _top_level_columns(self, node: exp.Expression) -> list[exp.Column]:
        """Columns of ``node`` ignoring nested subqueries (their scope differs)."""
        columns: list[exp.Column] = []

        def walk(current: exp.Expression) -> None:
            if isinstance(current, (exp.Select, exp.Subquery)):
                return
            if isinstance(current, exp.Column):
                columns.append(current)
            for child in current.iter_expressions():
                if isinstance(child, exp.Expression):
                    walk(child)

        if isinstance(node, exp.Expression):
            walk(node)
        return columns

    def _referenced_vars(self, node: exp.Expression, alias_map: dict[str, str]) -> set[str]:
        """Tuple variables referenced at the current scope level."""
        referenced: set[str] = set()
        for column in self._top_level_columns(node):
            table = self._col_table(column)
            if not table:
                continue  # unqualified columns resolve to the default variable
            var = alias_map.get(table)
            if var is None:
                raise SQLToTRCError(
                    f"column '{table}.{column.name}' references unknown "
                    f"table or alias '{table}'"
                )
            referenced.add(var)
        return referenced

    @staticmethod
    def _from_arg(node: exp.Select) -> exp.From | None:
        """Get the FROM clause, handling sqlglot v25+ arg rename."""
        return node.args.get("from") or node.args.get("from_")

    # ------------------------------------------------------ top-level SELECT
    def translate_select(self, select: exp.Select) -> tuple[str, str]:
        """Translate a SELECT tree into (TRC formula, free variable name)."""
        self._check_select_limits(select)

        from_node = self._from_arg(select)
        if from_node is None:
            raise SQLToTRCError("SELECT without FROM is not supported")
        source = from_node.this
        if not isinstance(source, exp.Table):
            raise SQLToTRCError("subqueries in FROM are not supported")

        free_var = self._fresh_free_var()
        table = source.name
        self._check_identifier(table, "table")
        alias = self._alias_of(source) or table
        self._check_identifier(alias, "alias")

        # SQL table/alias -> TRC tuple variable for this scope.
        alias_map: dict[str, str] = {alias: free_var, table: free_var}

        conjuncts: list[str] = [f"{table}({free_var})"]
        join_bodies: list[tuple[str, list[str]]] = []  # (var, EXISTS body parts)
        outer_where: list[str] = []

        for join in select.args.get("joins") or []:
            var, body, hoisted = self._translate_join(join, alias_map, free_var)
            join_bodies.append((var, body))
            outer_where.extend(hoisted)

        where = select.args.get("where")
        if where is not None:
            self._distribute_where(where.this, alias_map, outer_where, join_bodies, free_var)

        for var, body in join_bodies:
            conjuncts.append(self._format_exists(var, body))

        formula = " AND ".join(conjuncts + outer_where)
        return formula, free_var

    def _translate_join(
        self,
        join: exp.Join,
        alias_map: dict[str, str],
        free_var: str,
    ) -> tuple[str, list[str], list[str]]:
        """Translate one INNER/CROSS JOIN into an EXISTS body.

        Returns ``(join_var, body_parts, hoisted_conditions)``.  Conditions
        that do not reference the joined table are hoisted to the outer
        conjunction (they constrain the outer tuples directly).
        """
        kind = (join.args.get("kind") or "").upper()
        side = (join.args.get("side") or "").upper()
        if side:
            raise SQLToTRCError(
                f"{side} JOIN is not supported (TRC describes sets, not "
                "outer-joined rows)"
            )
        if kind == "OUTER":
            raise SQLToTRCError("OUTER JOIN without a side is not supported")

        target = join.this
        if not isinstance(target, exp.Table):
            raise SQLToTRCError("subqueries in JOIN are not supported")
        table = target.name
        self._check_identifier(table, "table")
        alias = self._alias_of(target) or table
        self._check_identifier(alias, "alias")

        var = self._fresh_join_var()
        alias_map.setdefault(alias, var)
        alias_map.setdefault(table, var)

        body: list[str] = [f"{table}({var})"]
        hoisted: list[str] = []
        if kind == "CROSS":
            return var, body, hoisted

        on = join.args.get("on")
        if on is None:
            raise SQLToTRCError(
                "JOIN without ON is not supported (only INNER ... ON and CROSS)"
            )
        for part in self._split_and(on):
            referenced = self._referenced_vars(part, alias_map)
            if var in referenced:
                body.append(self._translate_condition(part, alias_map, var))
            else:
                hoisted.append(self._translate_condition(part, alias_map, free_var))
        return var, body, hoisted

    def _distribute_where(
        self,
        condition: exp.Expression,
        alias_map: dict[str, str],
        outer_where: list[str],
        join_bodies: list[tuple[str, list[str]]],
        free_var: str,
    ) -> None:
        """Place each WHERE conjunct at the scope that can legally see it."""
        for part in self._split_and(condition):
            referenced = self._referenced_vars(part, alias_map)
            owners = {var for var, _ in join_bodies if var in referenced}
            if not owners:
                outer_where.append(self._translate_condition(part, alias_map, free_var))
            elif len(owners) == 1:
                owner = next(iter(owners))
                for var, body in join_bodies:
                    if var == owner:
                        body.append(self._translate_condition(part, alias_map, owner))
                        break
            else:
                raise SQLToTRCError(
                    "WHERE condition references multiple joined tables; "
                    "this shape cannot be expressed with nested EXISTS"
                )

    @staticmethod
    def _format_exists(var: str, body: list[str]) -> str:
        return f"(EXISTS {var} ({' AND '.join(body)}))"

    # ------------------------------------------------------------ conditions
    def _translate_condition(
        self,
        node: exp.Expression,
        alias_map: dict[str, str],
        default_var: str | None,
    ) -> str:
        """Translate a boolean expression into a TRC formula fragment."""
        if isinstance(node, exp.Paren):
            return self._translate_condition(node.this, alias_map, default_var)

        if isinstance(node, exp.And):
            left = self._translate_condition(node.left, alias_map, default_var)
            right = self._translate_condition(node.right, alias_map, default_var)
            return f"({left} AND {right})"

        if isinstance(node, exp.Or):
            left = self._translate_condition(node.left, alias_map, default_var)
            right = self._translate_condition(node.right, alias_map, default_var)
            return f"({left} OR {right})"

        if isinstance(node, exp.Not):
            inner = node.this
            if isinstance(inner, exp.Exists):
                return self._translate_exists(inner, alias_map, default_var, negated=True)
            if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null):
                value = self._translate_value(inner.this, alias_map, default_var)
                return f"({value} != NULL)"
            return f"NOT ({self._translate_condition(inner, alias_map, default_var)})"

        if isinstance(node, (exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE)):
            op = {
                exp.EQ: "=",
                exp.NEQ: "!=",
                exp.LT: "<",
                exp.LTE: "<=",
                exp.GT: ">",
                exp.GTE: ">=",
            }[type(node)]
            left = self._translate_value(node.this, alias_map, default_var)
            right = self._translate_value(node.expression, alias_map, default_var)
            return f"({left} {op} {right})"

        if isinstance(node, exp.Is):
            if not isinstance(node.expression, exp.Null):
                raise SQLToTRCError(
                    "IS only supports NULL comparisons (IS TRUE/FALSE are "
                    "outside the TRC grammar)"
                )
            value = self._translate_value(node.this, alias_map, default_var)
            return f"({value} = NULL)"

        if isinstance(node, exp.In):
            return self._translate_in(node, alias_map, default_var)

        if isinstance(node, exp.Between):
            value = self._translate_value(node.this, alias_map, default_var)
            low = self._translate_value(node.args["low"], alias_map, default_var)
            high = self._translate_value(node.args["high"], alias_map, default_var)
            return f"(({value} >= {low}) AND ({value} <= {high}))"

        if isinstance(node, exp.Exists):
            return self._translate_exists(node, alias_map, default_var, negated=False)

        if isinstance(node, exp.Boolean):
            return "TRUE" if node.this else "FALSE"

        if isinstance(node, exp.Null):
            return "NULL"

        raise SQLToTRCError(
            f"unsupported WHERE construct: {node.__class__.__name__}"
        )

    # --------------------------------------------------------------- values
    def _translate_value(
        self,
        node: exp.Expression,
        alias_map: dict[str, str],
        default_var: str | None,
    ) -> str:
        """Translate an arithmetic/column/literal expression into TRC."""
        if isinstance(node, exp.Paren):
            return self._translate_value(node.this, alias_map, default_var)

        if isinstance(node, exp.Column):
            table = self._col_table(node)
            if table:
                var = alias_map.get(table)
                if var is None:
                    raise SQLToTRCError(
                        f"column '{table}.{node.name}' references unknown "
                        f"table or alias '{table}'"
                    )
            else:
                var = default_var
            if var is None:
                raise SQLToTRCError(
                    f"cannot resolve column '{node.name}' to a tuple variable"
                )
            return f"{var}.{node.name}"

        if isinstance(node, exp.Literal):
            if node.is_string:
                return f"'{str(node.this).replace(chr(39), chr(39) * 2)}'"
            return str(node.this)

        if isinstance(node, exp.Null):
            return "NULL"

        if isinstance(node, exp.Boolean):
            return "TRUE" if node.this else "FALSE"

        if isinstance(node, exp.Neg):
            inner = self._translate_value(node.this, alias_map, default_var)
            return f"(0 - {inner})"

        if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
            op = {
                exp.Add: "+",
                exp.Sub: "-",
                exp.Mul: "*",
                exp.Div: "/",
            }[type(node)]
            left = self._translate_value(node.left, alias_map, default_var)
            right = self._translate_value(node.right, alias_map, default_var)
            return f"({left} {op} {right})"

        raise SQLToTRCError(
            f"unsupported expression: {node.__class__.__name__}"
        )

    # ------------------------------------------------------------ subqueries
    def _translate_exists(
        self,
        node: exp.Exists,
        alias_map: dict[str, str],
        default_var: str | None,
        negated: bool,
    ) -> str:
        var, body = self._translate_subquery(node.this, alias_map, default_var)
        kw = "NOT EXISTS" if negated else "EXISTS"
        return f"({kw} {var} ({body}))"

    def _translate_subquery(
        self,
        node: exp.Expression,
        alias_map: dict[str, str],
        default_var: str | None,
    ) -> tuple[str, str]:
        """Translate a correlated sub-SELECT into ``(var, EXISTS body)``."""
        if isinstance(node, exp.Subquery):
            node = node.this
        if not isinstance(node, exp.Select):
            raise SQLToTRCError("EXISTS/IN requires a SELECT subquery")
        self._check_select_limits(node)

        from_node = self._from_arg(node)
        if from_node is None:
            raise SQLToTRCError("subquery without FROM is not supported")
        source = from_node.this
        if not isinstance(source, exp.Table):
            raise SQLToTRCError("subqueries in FROM are not supported")
        if node.args.get("joins"):
            raise SQLToTRCError("JOINs inside subqueries are not supported")

        table = source.name
        self._check_identifier(table, "table")
        alias = self._alias_of(source) or table

        var = self._fresh_join_var()
        sub_map = dict(alias_map)
        sub_map[alias] = var
        sub_map[table] = var

        body: list[str] = [f"{table}({var})"]
        where = node.args.get("where")
        if where is not None:
            for part in self._split_and(where.this):
                body.append(self._translate_condition(part, sub_map, var))
        return var, " AND ".join(body)

    def _translate_in(
        self,
        node: exp.In,
        alias_map: dict[str, str],
        default_var: str | None,
    ) -> str:
        query = node.args.get("query")
        if query is not None:
            subq = query.this if isinstance(query, exp.Subquery) else query
            if not isinstance(subq, exp.Select):
                raise SQLToTRCError("IN (SELECT ...) requires a SELECT subquery")
            self._check_select_limits(subq)
            columns = subq.expressions
            if len(columns) != 1 or not isinstance(columns[0], exp.Column):
                raise SQLToTRCError(
                    "IN (SELECT ...) requires a single-column subquery"
                )
            left = self._translate_value(node.this, alias_map, default_var)
            var, body = self._translate_subquery(subq, alias_map, default_var)
            extra = f"({var}.{columns[0].name} = {left})"
            return f"(EXISTS {var} ({body} AND {extra}))"

        values = node.args.get("expressions") or []
        if not values:
            raise SQLToTRCError("empty IN (...) list is not supported")
        left = self._translate_value(node.this, alias_map, default_var)
        parts = [
            f"({left} = {self._translate_value(v, alias_map, default_var)})"
            for v in values
        ]
        return "(" + " OR ".join(parts) + ")"

    # -------------------------------------------------------------- limits
    def _check_select_limits(self, select: exp.Select) -> None:
        """Reject constructs outside the supported TRC grammar (fail loudly)."""
        if select.args.get("with"):
            raise SQLToTRCError("WITH (CTE) queries are not supported")
        if select.args.get("group"):
            raise SQLToTRCError(
                "GROUP BY is not supported (aggregation stays in the primary SQL)"
            )
        if select.args.get("having"):
            raise SQLToTRCError("HAVING is not supported")
        if select.args.get("limit"):
            raise SQLToTRCError("LIMIT is not supported")
        if select.args.get("lateral"):
            raise SQLToTRCError("LATERAL is not supported")
        if select.find(exp.AggFunc):
            raise SQLToTRCError(
                "aggregate functions are not supported (aggregation stays in "
                "the primary SQL)"
            )
        if select.find(exp.Window):
            raise SQLToTRCError("window functions are not supported")
