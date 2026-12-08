"""Deterministic TRC -> SQL (CREATE VIEW) compiler."""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
from lark import Lark, Token, Tree, UnexpectedInput
from .schemas import TRCExpression

DEFAULT_GRAMMAR_PATH = (Path(__file__).resolve().parents[2] / "trc_compiler" / "trc.lark")

# Regex to extract tuple variable names from SQL column references like "var"."col"
_SQL_VAR_REF = re.compile(r'"([a-zA-Z_]\w*)"\.')

class TRCCompilationError(Exception):
    """Raised when a TRC expression cannot be compiled into a SQL view."""

@dataclass(frozen=True)
class _SqlExpr:
    sql: str
    prec: int
    is_null: bool = False

_PREC_OR, _PREC_AND, _PREC_NOT, _PREC_CMP, _PREC_ADD, _PREC_MUL, _PREC_ATOM = (1, 2, 3, 4, 5, 6, 7)

class _TRCBuilder:
    def __init__(self):
        self.errors: list[str] = []
        self._var_table_map: dict[str, str] = {}  # every variable → table name

    @staticmethod
    @staticmethod
    def _parse_projection_items(proj, query_var):
        """Parse projection into list of (alias, source_var, source_col) or None."""
        if len(proj.children) == 1 and isinstance(proj.children[0], Tree) and proj.children[0].data == "tuple_var":
            return None  # { v | ... }
        items = []
        for child in proj.children:
            if not isinstance(child, Tree) or child.data != "projection_item":
                continue
            ec = child.children
            if len(ec) == 3:
                # tuple_var DOT IDENTIFIER = simple
                var = ec[0].children[0].value
                col = ec[2].value
                items.append((col, var, col))
            elif len(ec) == 5:
                # IDENTIFIER EQ IDENTIFIER DOT IDENTIFIER = rename
                alias = ec[0].value
                var = ec[2].value
                source = ec[4].value
                items.append((alias, var, source))
        return items
    @staticmethod
    def _find_relation(node):
        if node.data == "relation_atom":
            return node
        if hasattr(node, 'children') and len(node.children) == 1:
            child = node.children[0]
            if isinstance(child, Tree):
                return _TRCBuilder._find_relation(child)
        return None

    @staticmethod
    def _var_name(node):
        return node.children[0].value

    @staticmethod
    def _range_table(node):
        rel = _TRCBuilder._find_relation(node)
        qname = rel.children[0]
        return "::".join(c.value for c in qname.children if isinstance(c, Token) and c.type != "DBLCOLON")

    def _is_range_atom(self, tree, var):
        rel = self._find_relation(tree)
        if rel is None:
            return False
        if var is None:
            return True
        return self._var_name(rel.children[2]) == var

    def _split_conjuncts(self, tree):
        if tree.data == "conjunction":
            if len(tree.children) == 1:
                return self._split_conjuncts(tree.children[0])
            return self._split_conjuncts(tree.children[0]) + self._split_conjuncts(tree.children[2])
        if tree.data == "formula":
            return self._split_conjuncts(tree.children[0])
        if tree.data in ("implication", "disjunction", "negation", "atom") and len(tree.children) == 1:
            return self._split_conjuncts(tree.children[0])
        return [tree]

    def build(self, tree, distinct=False):
        proj = tree.children[1]
        formula = tree.children[3]
        conjuncts = self._split_conjuncts(formula)
        if (len(proj.children) == 1
                and isinstance(proj.children[0], Tree)
                and proj.children[0].data == "tuple_var"):
            query_var = self._var_name(proj.children[0])
        else:
            # Determine query_var from the formula (free variable from range atom)
            query_var = None
            for c in conjuncts:
                rel = self._find_relation(c)
                if rel is not None:
                    query_var = self._var_name(rel.children[2])
                    break
            if query_var is None:
                self._error("could not determine free variable from range atoms")
        proj_items = self._parse_projection_items(proj, query_var)
        env = {}
        range_atoms = [c for c in conjuncts if self._is_range_atom(c, query_var)]
        if len(range_atoms) == 1:
            # env maps variable name to table name for attribute resolution
            env[query_var] = query_var
            self._var_table_map[query_var] = self._range_table(range_atoms[0])
        elif not range_atoms:
            self._error(f"query variable '{query_var}' has no range atom such as '{query_var.upper()}({query_var})' in the top-level formula")
        else:
            tables = ", ".join(sorted({self._range_table(c) for c in range_atoms}))
            self._error(f"multiple range atoms for query variable '{query_var}' ({tables}): tuple intersection is not supported")
        self._check()
        if proj_items:
            joined_vars = {var for _, var, _ in proj_items if var != query_var}
        else:
            joined_vars = set()
        self._join_clauses = []
        self._joined_vars = joined_vars
        self._top_level_vars = set(env.keys()) | joined_vars  # vars visible at top level
        where_parts = []
        for c in conjuncts:
            if range_atoms and c is range_atoms[0]:
                continue
            where_parts.append(self._translate_formula(c, dict(env)))
        self._check()
        distinct_kw = "DISTINCT " if distinct else ""
        if proj_items is None:
            col_expr = f'"{query_var}".*'
        else:
            col_parts = []
            for alias, src_var, source in proj_items:
                if alias == source:
                    col_parts.append(f'"{src_var}"."{source}"')
                else:
                    col_parts.append(f'"{src_var}"."{source}" AS "{alias}"')
            col_expr = ", ".join(col_parts)
        from_parts = [f'FROM "{self._range_table(range_atoms[0])}" AS "{query_var}"']
        from_parts.extend(self._join_clauses)
        from_line = "\n".join(from_parts)
        filtered_where = [w for w in where_parts if w != "(1 = 1)"]
        sql = f'SELECT {distinct_kw}{col_expr}\n{from_line}'
        if filtered_where:
            sql += "\nWHERE " + "\n  AND ".join(filtered_where)
        return sql

    def _translate_formula(self, node, env):
        data = node.data
        if data == "formula":
            return self._translate_formula(node.children[0], env)
        if data == "implication":
            if len(node.children) == 1:
                return self._translate_formula(node.children[0], env)
            a = self._translate_formula(node.children[0], env)
            c = self._translate_formula(node.children[2], env)
            return f"((NOT ({a})) OR ({c}))"
        if data == "disjunction":
            if len(node.children) == 1:
                return self._translate_formula(node.children[0], env)
            parts = [self._translate_formula(node.children[i], env) for i in range(0, len(node.children), 2)]
            return "((" + ") OR (".join(parts) + "))"
        if data == "conjunction":
            if len(node.children) == 1:
                return self._translate_formula(node.children[0], env)
            parts = [self._translate_formula(node.children[i], env) for i in range(0, len(node.children), 2)]
            return "((" + ") AND (".join(parts) + "))"
        if data == "negation":
            if len(node.children) == 1:
                return self._translate_formula(node.children[0], env)
            inner = node.children[1]
            if inner.data == "negation" and len(inner.children) == 1 and inner.children[0].data == "quantified" and inner.children[0].children[0].children[0].type == "EXISTS":
                return self._translate_quantified(inner.children[0], env, negated=True)
            return f"NOT ({self._translate_formula(inner, env)})"
        if data == "quantified":
            return self._translate_quantified(node, env, negated=False)
        if data == "atom":
            child = node.children[0]
            if isinstance(child, Token):
                if child.type == "LPAR":
                    return self._translate_formula(node.children[1], env)
                return "1" if child.type == "TRUE" else "0"
            if child.data == "boolean":
                return "1" if child.children[0].type == "TRUE" else "0"
            return self._translate_formula(child, env)
        if data == "relation_atom":
            var = self._var_name(node.children[2])
            table = self._range_table(node)
            if var in env:
                self._error(f"relation atom '{table}({var})' on already ranged variable '{var}': tuple intersection not supported")
            else:
                self._error(f"relation atom '{table}({var})' is not a valid range atom here: variable '{var}' is never introduced by a quantifier")
            return "(1 = 1)"
        if data == "comparison":
            return self._translate_comparison(node, env)
        if data == "boolean":
            return "1" if node.children[0].type == "TRUE" else "0"
        self._error(f"unsupported formula construct: {data}")
        return "(1 = 1)"

    def _translate_quantified(self, node, env, negated=False):
        quant = node.children[0].children[0].type
        var = self._var_name(node.children[1])
        body = node.children[3]
        if quant == "FORALL":
            return self._translate_forall(node, env)
        conjuncts = self._split_conjuncts(body)
        ranges = [c for c in conjuncts if self._is_range_atom(c, var)]
        if len(ranges) == 1:
            table = self._range_table(ranges[0])
            self._var_table_map[var] = table
            sub_env = dict(env)
            sub_env[var] = table
            parts = [self._translate_formula(c, sub_env) for c in conjuncts if c is not ranges[0]]
            if not negated and quant == "EXISTS" and var in getattr(self, "_joined_vars", set()):
                # Guard: all variables referenced in the ON condition must be
                # visible at the top level (in _top_level_vars).  If a JOIN
                # references a variable that is only visible inside a nested
                # quantifier scope, the generated SQL would be invalid because
                # that variable does not exist in the top-level FROM clause.
                if parts:
                    refs_in_parts: set[str] = set()
                    for p in parts:
                        refs_in_parts.update(_SQL_VAR_REF.findall(p))
                    top_level_vars = getattr(self, "_top_level_vars", set()) | getattr(self, "_joined_vars", set())
                    outside = refs_in_parts - top_level_vars
                    if outside:
                        self._error(
                            f"variable '{var}' is used in the projection but its "
                            f"EXISTS quantifier cannot be converted to a top-level JOIN "
                            f"because the join condition references "
                            f"{', '.join(sorted(outside))}, which {'are' if len(outside) > 1 else 'is'} "
                            f"only visible inside a nested quantifier scope. "
                            f"Restructure the TRC so that the conditions involving "
                            f"{', '.join(sorted(outside))} are "
                            f"not inside the quantifier for '{var}'."
                        )
                        # Fall back to EXISTS — the error will be raised by
                        # _check() before the invalid SQL is ever used.
                        return self._format_exists(table, var, parts, negated)
                on_clause = " AND ".join(parts) if parts else "1 = 1"
                self._join_clauses.append(f'JOIN {table} AS "{var}" ON {on_clause}')
                return "(1 = 1)"
            return self._format_exists(table, var, parts, negated)
        if not ranges:
            self._error(f"quantified variable '{var}' has no range atom such as '{var.upper()}({var})' as a top-level conjunct of its body")
        else:
            tables = ", ".join(sorted({self._range_table(c) for c in ranges}))
            self._error(f"quantified variable '{var}' has multiple range atoms ({tables}); exactly one range atom per quantifier is supported")
        kw = "NOT EXISTS" if negated else "EXISTS"
        return f"{kw} (SELECT 1 WHERE 1 = 0)"

    def _translate_forall(self, node, env):
        var = self._var_name(node.children[1])
        body = node.children[3]
        inner = body.children[0] if body.data == "formula" else body
        if inner.data != "implication" or len(inner.children) != 3:
            self._error(f"FORALL over '{var}' is only supported in the canonical shape FORALL {var} (R({var}) AND ... -> F); use the equivalent NOT EXISTS form otherwise")
            return "EXISTS (SELECT 1 WHERE 1 = 0)"
        antecedent, consequent = inner.children[0], inner.children[2]
        conjuncts = self._split_conjuncts(antecedent)
        ranges = [c for c in conjuncts if self._is_range_atom(c, var)]
        if len(ranges) != 1:
            self._error(f"FORALL over '{var}': the antecedent must contain exactly one range atom '{var.upper()}({var})'")
            return "EXISTS (SELECT 1 WHERE 1 = 0)"
        sub_env = dict(env)
        sub_env[var], table = env.get(var, var), self._range_table(ranges[0])
        self._var_table_map[var] = table
        sub_env[var] = table
        parts = [self._translate_formula(c, sub_env) for c in conjuncts if c is not ranges[0]]
        parts.append(f"NOT ({self._translate_formula(consequent, sub_env)})")
        return self._format_exists(self._range_table(ranges[0]), var, parts, negated=True)

    def _format_exists(self, table, var, where, negated):
        lines = ["SELECT 1", f'FROM "{table}" AS "{var}"']
        if where:
            lines.append(f'WHERE {" AND ".join(where)}')
        kw = "NOT EXISTS" if negated else "EXISTS"
        return f"{kw} (\n        " + "\n    ".join(lines) + "\n      )"

    def _translate_comparison(self, node, env):
        left = self._translate_expr(node.children[0], env)
        child = node.children[1]
        op = child.children[0].value if isinstance(child, Tree) else child.value
        right = self._translate_expr(node.children[2], env)
        # Translate NULL comparisons to IS NULL / IS NOT NULL
        if right == "NULL":
            if op == "=":
                return f"({left} IS NULL)"
            if op in ("!=", "<>"):
                return f"({left} IS NOT NULL)"
        if left == "NULL":
            if op == "=":
                return f"({right} IS NULL)"
            if op in ("!=", "<>"):
                return f"({right} IS NOT NULL)"
        return f"({left} {op} {right})"

    def _translate_expr(self, node, env):
        data = node.data
        if data in ("expr", "term"):
            left = self._translate_expr(node.children[0], env)
            if len(node.children) == 3:
                child = node.children[1]
                # Grammar inlines PLUS/MINUS/TIMES/DIVIDE as bare Tokens
                op = child.children[0].value if isinstance(child, Tree) else child.value
                right = self._translate_expr(node.children[2], env)
                return f"({left} {op} {right})"
            return left
        if data == "factor":
            child = node.children[0]
            if isinstance(child, Tree):
                if child.data == "attribute_ref":
                    var = child.children[0].children[0].value
                    col = child.children[2].value
                    if var not in env:
                        defining_table = self._var_table_map.get(var)
                        # Build the enclosing scope chain (quantifier variables
                        # that ARE in scope, excluding the free variable).
                        enclosing = [
                            v for v in env
                            if v != self._query_var and v in self._var_table_map
                        ] if hasattr(self, "_query_var") else []

                        if defining_table:
                            # Build a concrete before/after example showing
                            # the scoping issue and how to fix it.
                            enc_info_parts = []
                            for enc_var in enclosing:
                                enc_table = self._var_table_map.get(enc_var, "?")
                                enc_info_parts.append(
                                    f"exists {enc_var} ({enc_table}({enc_var}) AND ...)"
                                )
                            enc_str = " ".join(enc_info_parts) if enc_info_parts else ""

                            if enclosing:
                                last_enc_var = enclosing[-1]
                                last_enc_table = self._var_table_map.get(last_enc_var, "?")
                                msg = (
                                    f"variable '{var}' used in '{var}.{col}' "
                                    f"is not in scope here (inside: "
                                    f"exists {', '.join(enclosing)}).\n"
                                    f"  '{var}' is defined inside:  "
                                    f"exists {var} ({defining_table}({var}) AND ...)\n"
                                    f"  You reference it inside: {enc_str}\n"
                                    f"  These are SIBLING scopes — '{var}' is NOT "
                                    f"visible inside 'exists {last_enc_var}'.\n"
                                    f"\n"
                                    f"  FIX: Move the entire "
                                    f"'exists {last_enc_var}(...)' clause "
                                    f"INSIDE 'exists {var}(...)':\n"
                                    f"    exists {var} ({defining_table}({var}) AND ...\n"
                                    f"               AND "
                                    f"exists {last_enc_var} ({last_enc_table}({last_enc_var}) AND ...))"
                                )
                            else:
                                msg = (
                                    f"variable '{var}' used in '{var}.{col}' "
                                    f"is not in scope here.\n"
                                    f"  '{var}' is defined inside:  "
                                    f"exists {var} ({defining_table}({var}) AND ...)\n"
                                    f"  You reference it at:  the top-level formula "
                                    f"(outside any quantifier)\n"
                                    f"  The top level cannot see inside quantifier bodies.\n"
                                    f"\n"
                                    f"  FIX: Move the reference to '{var}.{col}' inside "
                                    f"the quantifier that defines '{var}':\n"
                                    f"    exists {var} ({defining_table}({var}) AND ...\n"
                                    f"               AND {var}.{col} = ...)"
                                )
                            self._error(msg)
                        else:
                            self._error(
                                f"variable '{var}' used in '{var}.{col}' is never "
                                f"introduced by any range atom anywhere in the TRC. "
                                f"Add a quantifier with a range atom that defines it, "
                                f"e.g.:\n"
                                f"    exists {var} (SomeTable({var}) AND ...)"
                            )
                    return f'"{var}"."{col}"'
                if child.data == "constant":
                    c = child.children[0]
                    if c.type == "STRING":
                        val = c.value[1:-1]  # strip outer quotes
                        # Unescape common backslash sequences from the TRC literal
                        val = val.replace("\\'", "'").replace('\\"', '"').replace("\\\\", "\\")
                        # Convert to SQL single-quote escaping (double the quotes)
                        val = val.replace("'", "''")
                        return f"'{val}'"
                    if c.type == "NULL":
                        return "NULL"
                    return c.value
                return self._translate_expr(child, env)
            # Handle parenthesized expression: LPAR expr RPAR
            if child.type == "LPAR":
                return self._translate_expr(node.children[1], env)
            return str(child)
        return str(node.children[0]) if node.children else ""

    def _error(self, msg):
        if msg not in self.errors:
            self.errors.append(msg)

    def _check(self):
        if self.errors:
            raise TRCCompilationError("; ".join(self.errors))


class TRCCompiler:
    SUPPORTED_GRAMMAR = ("projection", "selection", "join", "anti-join", "forall-implication", "boolean-connectives", "arithmetic")

    def __init__(self, grammar_path=None, distinct=True):
        self.grammar_path = Path(grammar_path) if grammar_path else DEFAULT_GRAMMAR_PATH
        self.distinct = distinct
        self._parser = None

    def compile(self, trc, view_name):
        tree = self._parse(trc.text)
        select = _TRCBuilder().build(tree, distinct=self.distinct)
        return f"CREATE VIEW \"{view_name}\" AS\n{select}"

    def validate(self, trc):
        try:
            tree = self._parse(trc.text)
            _TRCBuilder().build(tree)
        except TRCCompilationError as exc:
            return [str(exc)]
        return []

    def _get_parser(self):
        if self._parser is None:
            if not self.grammar_path.exists():
                raise TRCCompilationError(f"TRC grammar file not found: {self.grammar_path}")
            self._parser = Lark.open(str(self.grammar_path), start="query", parser="lalr", maybe_placeholders=False)
        return self._parser

    def _parse(self, text):
        try:
            return self._get_parser().parse(text)
        except (UnexpectedInput, TRCCompilationError) as exc:
            raise TRCCompilationError(f"parse error: {exc}") from exc

    @staticmethod
    def parse_projection_items(proj, query_var):
        return _TRCBuilder._parse_projection_items(proj, query_var)
