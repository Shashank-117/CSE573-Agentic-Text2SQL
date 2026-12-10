"""Two-phase Text2SQL agent: primary (idealized SQL) + view (TRC / real schema)."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Callable

from lark import Token, Tree

from text2sql_compiler import TRCCompilationError, TRCCompiler
from text2sql_compiler.schemas import TRCExpression
from text2sql_eval.contracts import Budget, PredictionResult, QuestionInput, Status
from text2sql_eval.sandbox import ExecResult, ViewDefinition, run_query
from text2sql_eval.sandbox import _connect_read_only, _create_views, _install_deadline, _classify_error
from text2sql_eval.sql_safety import check_read_only
from text2sql_llm import GenerationParams, GpuPeakSampler, LLMClient, LLMError, Message
from text2sql_retrieval import build_table_docs, select_tables, table_columns

from .dialect_hints import dialect_hints
from .prompts import (TWO_AGENT_PROMPT_VERSION, SQLITE_META_NOTE,
                      PRIMARY_AGENT_SYSTEM, PRIMARY_AGENT_USER,
                      PRIMARY_REPAIR_USER,
                      VIEW_AGENT_SYSTEM, VIEW_REPAIR_SYSTEM, VIEW_REPAIR_USER)
from .repair_feedback import SchemaIndex, explain_error
from text2sql_data.schema import extract_sqlite_schema

PRIMARY_RE = re.compile(
    r"INTENT:\s*(.*?)\s*SQL:\s*(?:```\w*\s*)?(.*?)(?:```\s*)?"
    r"\s*DECLARED_TABLES:\s*(.*)$",
    re.DOTALL | re.IGNORECASE,
)

_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_]+")

def _sanitize_name(name: str) -> str:
    sanitized = _SANITIZE_RE.sub("_", name).strip("_")
    return sanitized if sanitized else "unnamed"


def _make_view_name(declared_name: str) -> str:
    """Generate a unique view name by appending a 6-char hash."""
    base = _sanitize_name(declared_name)
    h = hashlib.sha256(declared_name.encode()).hexdigest()[:6]
    return f"{base}_{h}"

def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:\w+)?\s*\n?(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    text = re.sub(r"```\s*$", "", text)
    return text.strip()

def _parse_primary_output(text: str) -> dict[str, Any] | None:
    m = PRIMARY_RE.search(text)
    if not m:
        return None
    intent = m.group(1).strip()
    sql = m.group(2).strip()
    tables_raw = _strip_fences(m.group(3))
    try:
        declared_tables = json.loads(tables_raw)
    except json.JSONDecodeError:
        declared_tables = []
    return {"intent": intent, "sql": sql, "declared_tables": declared_tables}

def _parse_trc_json(text: str) -> list[dict[str, str]] | None:
    # Strip markdown code fences
    cleaned = text.strip()
    cleaned = re.sub(r'^```\w*\s*\n?', '', cleaned)
    cleaned = re.sub(r'\n?```\s*$', '', cleaned)
    cleaned = cleaned.strip()

    try:
        items = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: try extracting a JSON array
        array_match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        raw = array_match.group(0) if array_match else cleaned
        try:
            items = json.loads(raw)
        except json.JSONDecodeError:
            return None

    # Wrap single object in list
    if isinstance(items, dict):
        items = [items]

    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, dict) or "declared_table" not in item or "trc" not in item:
            return None
    return items

def _build_user_evidence(question, budget, estimate):
    if not question.evidence:
        return ""
    parts, used = [], 0
    for doc in question.evidence:
        block = f"[{doc.doc_id}]\n{doc.text}"
        tokens = estimate(block)
        if used + tokens > budget:
            break
        parts.append(block)
        used += tokens
    if parts:
        return "Documentation:\n\n" + "\n\n".join(parts) + "\n\n"
    return ""

def _retrieve_schema(question, config):
    docs = build_table_docs(question.db_path, question.db_id, sample_rows=config.sample_rows)
    selection = select_tables(
        question.question, docs,
        token_budget=config.schema_token_budget,
        estimate_tokens=config.estimate_tokens,
        top_k=config.schema_top_k,
    )
    return "\n\n".join(t.prompt_text for t in selection.tables)

def _find_relation_node(t):
    if hasattr(t, 'data') and getattr(t, 'data', None) == 'relation_atom':
        return t.children[0]
    if hasattr(t, 'data') and t.data == 'quantified':
        return None  # don't descend into EXISTS/FORALL; only top-level relation atoms
    if hasattr(t, 'children'):
        for c in t.children:
            res = _find_relation_node(c)
            if res is not None:
                return res
    return None

def _all_relation_tables(t):
    names = []
    if hasattr(t, 'data') and getattr(t, 'data', None) == 'relation_atom':
        qname = t.children[0]
        parts = [c.value for c in qname.children if isinstance(c, Token) and c.type != "DBLCOLON"]
        if parts:
            names.append(parts[0])
    if hasattr(t, 'children'):
        for c in t.children:
            names.extend(_all_relation_tables(c))
    return names
def _collect_relation_atoms(node):
    """Collect all (table_name, var_name) pairs from relation_atom nodes anywhere in the tree.
    
    Unlike _find_relation_node, this descends into quantified (EXISTS/FORALL) scopes
    because body-column validation needs the complete picture.
    """
    atoms = []
    if isinstance(node, Tree):
        if node.data == "relation_atom":
            qname = node.children[0]
            parts = [c.value for c in qname.children if isinstance(c, Token) and c.type != "DBLCOLON"]
            table_name = parts[0] if parts else "?"
            var_name = node.children[2].children[0].value
            atoms.append((table_name, var_name))
        for child in node.children:
            if isinstance(child, (Tree, Token)):
                atoms.extend(_collect_relation_atoms(child))
    return atoms


def _collect_top_level_relation_atoms(node):
    """Collect all (table_name, var_name) pairs from top-level relation_atom nodes.

    Unlike _collect_relation_atoms, this does NOT descend into quantified
    (EXISTS/FORALL) scopes — it only collects bare range atoms at the top
    level of the formula body (i.e., those that would be the free variable
    or are incorrectly placed without a quantifier).
    """
    atoms = []
    if isinstance(node, Tree):
        if node.data == "relation_atom":
            qname = node.children[0]
            parts = [c.value for c in qname.children if isinstance(c, Token) and c.type != "DBLCOLON"]
            table_name = parts[0] if parts else "?"
            var_name = node.children[2].children[0].value
            atoms.append((table_name, var_name))
        elif node.data == "quantified":
            # Stop: don't descend into EXISTS/FORALL scopes
            return atoms
        for child in node.children:
            if isinstance(child, (Tree, Token)):
                atoms.extend(_collect_top_level_relation_atoms(child))
    return atoms





def _collect_attribute_refs(node):
    """Collect all (var_name, col_name) pairs from attribute_ref nodes anywhere in the tree.
    
    Descends into all scopes (including EXISTS/FORALL) since the body validation
    must check every column reference in the TRC formula.
    """
    refs = []
    if isinstance(node, Tree):
        if node.data == "attribute_ref":
            var = node.children[0].children[0].value
            col = node.children[2].value
            refs.append((var, col))
        for child in node.children:
            if isinstance(child, (Tree, Token)):
                refs.extend(_collect_attribute_refs(child))
    return refs



@lru_cache(maxsize=32)
def _build_fk_map(db_path: str) -> tuple[dict[str, tuple[tuple[str, str, str], ...]], dict[str, tuple[tuple[str, str, str], ...]]]:
    """Build forward and reverse FK lookup maps from the database schema (cached).

    Returns (fk_map, rev_fk_map):
      fk_map[table] = ((fk_column, ref_table, ref_column), ...)
      rev_fk_map[table] = ((ref_column, fk_table, fk_column), ...)
    """
    schema = extract_sqlite_schema(db_path)
    fk_map: dict[str, list[tuple[str, str, str]]] = {}
    rev_fk_map: dict[str, list[tuple[str, str, str]]] = {}
    for table in schema["tables"]:
        name = table["name"]
        pairs: list[tuple[str, str, str]] = []
        for fk in table.get("foreign_keys", []):
            pairs.append((fk["column"], fk["references_table"], fk["references_column"]))
        if pairs:
            fk_map[name] = pairs
        for fk in table.get("foreign_keys", []):
            ref_table = fk["references_table"]
            rev_fk_map.setdefault(ref_table, []).append(
                (fk["references_column"], name, fk["column"])
            )
    # Convert to immutable tuples for caching safety
    return (
        {k: tuple(v) for k, v in fk_map.items()},
        {k: tuple(v) for k, v in rev_fk_map.items()},
    )

def _render_fk_graph(db_path: str) -> str:
    """Build a graph-like FK relationship text for the view agent prompt.

    Produces a single list of bidirectional edges (↔).  Every declared FK
    becomes one edge.  Additionally, when two tables both reference the same
    column in a third table, an edge is added between those two tables.
    Returns an empty string when there are no relationships.
    """
    fk_map, rev_fk_map = _build_fk_map(db_path)
    if not fk_map and not rev_fk_map:
        return ""

    edges: set[tuple[str, str, str, str]] = set()

    # Step 1: each declared FK becomes one bidirectional edge
    for table in fk_map:
        for fk_col, ref_table, ref_col in fk_map[table]:
            a = (table, fk_col)
            b = (ref_table, ref_col)
            if a <= b:
                edges.add((table, fk_col, ref_table, ref_col))
            else:
                edges.add((ref_table, ref_col, table, fk_col))

    # Step 2: shared-reference edges — two tables both FK to the same target column
    for ref_table, ref_list in rev_fk_map.items():
        # Group referencing (fk_table, fk_col) pairs by the target column
        by_col: dict[str, list[tuple[str, str]]] = {}
        for ref_col, fk_table, fk_col in ref_list:
            by_col.setdefault(ref_col, []).append((fk_table, fk_col))
        # For each target column with ≥2 sources, add cross-edges
        for ref_col, sources in by_col.items():
            if len(sources) < 2:
                continue
            # Sort so canonical order is deterministic
            sources_sorted = sorted(sources)
            for i in range(len(sources_sorted)):
                for j in range(i + 1, len(sources_sorted)):
                    t1, c1 = sources_sorted[i]
                    t2, c2 = sources_sorted[j]
                    a = (t1, c1)
                    b = (t2, c2)
                    if a <= b:
                        edges.add((t1, c1, t2, c2))
                    else:
                        edges.add((t2, c2, t1, c1))

    if not edges:
        return ""

    lines = [
        "=== FOREIGN KEY RELATIONSHIPS (graph) ===",
        "The ONLY valid join paths. Never join on name similarity alone.",
        "If no direct edge exists, chain through intermediate tables.",
        "",
    ]

    for t1, c1, t2, c2 in sorted(edges):
        lines.append(f"  {t1}.{c1}  ↔  {t2}.{c2}")

    lines.append("")
    lines.append(
        "To join tables with no direct edge, trace a path through "
        "intermediate tables."
    )
    return "\n".join(lines)

def _unwrap_expr(node: Tree) -> Tree | None:
    """Drill through expr -> term -> factor to reach an attribute_ref."""
    if node.data == "attribute_ref":
        return node
    if node.data in ("expr", "term", "factor"):
        if node.children:
            return _unwrap_expr(node.children[0])
    return None


def _collect_equalities(tree: Tree) -> list[tuple[str, str, str, str]]:
    """Collect all (var1, col1, var2, col2) from A.col1 = B.col2 in the formula.

    Only returns comparisons where both sides are attribute references
    from different tuple variables (i.e. potential join conditions).
    """
    equalities: list[tuple[str, str, str, str]] = []

    def walk(node):
        if isinstance(node, Tree):
            if node.data == "comparison":
                comp_op_node = node.children[1]
                if hasattr(comp_op_node, "data") and comp_op_node.data == "comp_op":
                    op_token = comp_op_node.children[0]
                    if op_token.type == "EQ":
                        left = _unwrap_expr(node.children[0])
                        right = _unwrap_expr(node.children[2])
                        if left is not None and right is not None:
                            var1 = left.children[0].children[0].value
                            col1 = left.children[2].value
                            var2 = right.children[0].children[0].value
                            col2 = right.children[2].value
                            if var1 != var2:
                                equalities.append((var1, col1, var2, col2))
            for child in node.children:
                if isinstance(child, (Tree,)):
                    walk(child)

    walk(tree)
    return equalities


def _validate_fk_joins(trc_tree: Tree, db_path: str,
                       var_table_map: dict[str, str],
                       declared_table: str) -> str | None:
    """Check cross-variable equalities in TRC against declared FKs.

    Returns an error string if any equality is not a declared FK, or None.
    """
    fk_map, rev_fk_map = _build_fk_map(db_path)
    equalities = _collect_equalities(trc_tree)

    for var1, col1, var2, col2 in equalities:
        table1 = var_table_map.get(var1)
        table2 = var_table_map.get(var2)
        if table1 is None or table2 is None:
            continue

        # Check direction 1: table1 has FK (col1 -> table2.col2)
        fk_match = False
        for fk_col, ref_table, ref_col in fk_map.get(table1, []):
            if fk_col == col1 and ref_table == table2 and ref_col == col2:
                fk_match = True
                break
        if fk_match:
            continue

        # Check direction 2: table2 has FK (col2 -> table1.col1)
        for fk_col, ref_table, ref_col in fk_map.get(table2, []):
            if fk_col == col2 and ref_table == table1 and ref_col == col1:
                fk_match = True
                break
        if fk_match:
            continue

        # Not a declared FK — report error with available FK paths
        fk_paths1 = fk_map.get(table1, [])
        fk_paths2 = fk_map.get(table2, [])
        rev_paths1 = rev_fk_map.get(table1, [])
        rev_paths2 = rev_fk_map.get(table2, [])

        lines = [
            "CRITICAL: The join '{}.{} = {}.{}' is NOT a declared FOREIGN KEY.".format(
                var1, col1, var2, col2),
            "  Tables: '{}' ({}) and '{}' ({}).".format(table1, var1, table2, var2),
            "  Two columns both containing 'Id' in their name does NOT",
            "  mean they are related.  ONLY join on columns linked by a",
            "  FOREIGN KEY declaration in the DDL.",
        ]
        if fk_paths1:
            lines.append("  FK paths FROM '{}' ({}):".format(table1, var1))
            for fk_c, ref_t, ref_c in fk_paths1:
                lines.append("    {}.{} = <v>.{}  (\u2192 {})".format(var1, fk_c, ref_c, ref_t))
        if rev_paths1:
            lines.append("  Tables referencing '{}' ({}):".format(table1, var1))
            for ref_c, fk_t, fk_c in rev_paths1:
                lines.append("    <v>.{} = {}.{}  (FROM {})".format(fk_c, var1, ref_c, fk_t))
        if fk_paths2:
            lines.append("  FK paths FROM '{}' ({}):".format(table2, var2))
            for fk_c, ref_t, ref_c in fk_paths2:
                lines.append("    {}.{} = <v>.{}  (\u2192 {})".format(var2, fk_c, ref_c, ref_t))
        if rev_paths2:
            lines.append("  Tables referencing '{}' ({}):".format(table2, var2))
            for ref_c, fk_t, fk_c in rev_paths2:
                lines.append("    <v>.{} = {}.{}  (FROM {})".format(fk_c, var2, ref_c, fk_t))
        lines.append("  If no direct FK exists, chain through intermediate tables.")

        return "\n".join(lines)

    return None


def _resolve_table(name: str | None, real_cols: dict) -> str | None:
    """Case-insensitive table name lookup. Returns the real_cols key if found."""
    if name is None or not real_cols:
        return None
    if name in real_cols:
        return name
    lower = name.lower()
    for k in real_cols:
        if k.lower() == lower:
            return k
    return None

def _validate_trc_body_columns(tree: Tree, real_cols: dict[str, tuple[str, ...]],
                                declared_table: str) -> list[str]:
    """Check every table and column reference in the TRC formula body against the real schema.
    
    Builds a tuple-variable → table mapping from all relation_atom nodes in the
    formula (including inside EXISTS/FORALL scopes), then validates every
    attribute_ref against that mapping. Returns a list of error messages
    (empty list means all references are valid).
    """
    formula = tree.children[3]
    errors: list[str] = []

    # Step 1: build var → table mapping from every relation_atom
    relation_atoms = _collect_relation_atoms(formula)
    var_table_map: dict[str, str] = {}
    for table_name, var_name in relation_atoms:
        if var_name in var_table_map and var_table_map[var_name] != table_name:
            # Warn about conflicting mappings — rare but possible
            errors.append(
                f"Variable '{var_name}' is ranged over multiple tables "
                f"('{var_table_map[var_name]}' and '{table_name}') in the TRC body. "
                f"Each variable should have exactly one range atom."
            )
        var_table_map[var_name] = table_name

    # Step 2: validate every table name from relation atoms
    table_names_seen: set[str] = set()
    for table_name, var_name in relation_atoms:
        if table_name in table_names_seen:
            continue
        table_names_seen.add(table_name)
        resolved = _resolve_table(table_name, real_cols)
        if resolved is None:
            real_names = sorted(real_cols.keys())
            sug_table, _ = _suggest_table_col(table_name, real_cols)
            hint = f" Did you mean '{sug_table}'?" if sug_table else ""
            errors.append(
                f"Table '{table_name}' referenced by variable '{var_name}' "
                f"does not exist in the database.{hint} "
                f"Available tables: {real_names}"
            )

    # Step 3: validate every attribute reference
    attr_refs = _collect_attribute_refs(formula)
    for var_name, col_name in attr_refs:
        table_name = var_table_map.get(var_name)
        if table_name is None:
            errors.append(
                f"Variable '{var_name}' in '{var_name}.{col_name}' "
                f"is not ranged over any table in the TRC body. "
                f"Add a relation atom like SomeTable({var_name}) for it."
            )
            continue

        resolved_table = _resolve_table(table_name, real_cols)
        if resolved_table is None:
            # Table was already reported above; no need to duplicate
            continue

        available_cols = real_cols.get(resolved_table, ())

        if col_name not in available_cols:
            # Step 1: within-table suggestion — find the closest column IN the
            # SAME table.  This avoids the misleading suggestion where a column
            # like 'MakeId' doesn't exist in model_list and the matcher picks
            # 'car_names.MakeId' as best global match (which the LLM already
            # knows about).  For model_list, the within-table match would be
            # 'ModelId' or 'Model' — much more useful.
            within_best, within_score = "", 0.0
            for col in available_cols:
                score = difflib.SequenceMatcher(
                    None, col_name.lower(), col.lower()).ratio()
                if score > within_score:
                    within_score = score
                    within_best = col
            if within_score > 0.3:
                hint = (f" Did you mean '{var_name}.{within_best}' (in table "
                        f"'{resolved_table}')?")
            else:
                # Step 2: fall back to cross-table suggestion only when no
                # reasonable match exists within the current table.
                sug_table, sug_col = _suggest_table_col(col_name, real_cols)
                hint = (f" Did you mean '{sug_table}.{sug_col}'?"
                        if sug_table and sug_col else "")
            errors.append(
                f"Column '{var_name}.{col_name}' does not exist in table "
                f"'{resolved_table}'.{hint} "
                f"Available columns: {sorted(available_cols)}"
            )

    return errors


def _suggest_table_col(declared_col: str, real_cols: dict[str, tuple[str, ...]]) -> tuple[str, str]:
    best_table, best_col, best_score = None, None, 0.0
    for table, cols in real_cols.items():
        for col in (cols or ()):
            score = difflib.SequenceMatcher(None, declared_col.lower(), col.lower()).ratio()
            if score > best_score:
                best_table, best_col, best_score = table, col, score
    if best_table is not None and best_score > 0.3:
        return (best_table, best_col)
    return ("", "")

_EXISTS_REVERSED_RE = re.compile(
    r"\b(EXISTS|FORALL)\s+(\w+)\s*\(\s*(\w+)\s*\)", re.IGNORECASE
)
_EXISTS_NO_VAR_RE = re.compile(r"\b(EXISTS|FORALL)\s*\(", re.IGNORECASE)
_AGGREGATION_IN_TRC_RE = re.compile(
    r"\b(GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT)\b|"
    r"\b(COUNT|SUM|AVG|MIN|MAX|DISTINCT)\s*\(",
    re.IGNORECASE,
)


def _explain_trc_parse_error(trc_text: str, message: str) -> str:
    """Turn a raw TRC parse error into an actionable repair hint."""
    # Check for dotted references in relation atoms: Has_Pet(v.StuID)
    if 'DOT' in message and 'RPAR' in message and re.search(
            r'\([A-Za-z_]\w*\.[A-Za-z_]\w*\)', trc_text):
        return (
            "TRC parse error: relation atoms cannot contain dotted references "
            "(e.g., Has_Pet(v.StuID)).\n"
            "  In a relation atom like Has_Pet(v), the argument must be a bare tuple\n"
            "  variable — just 'v', not 'v.StuID'.\n"
            "  To express a condition on a column, put the column reference outside\n"
            "  the relation atom:\n"
            "  Instead of:  Has_Pet(v.StuID)\n"
            "  Use:         Has_Pet(v) AND v.StuID = ...\n"
            "  (Raw parse error: {message})"
        )

    # Check for embedded SQL subquery (SELECT ... FROM ... JOIN ...)
    if re.search(r'\bSELECT\b', trc_text, re.IGNORECASE):
        return (
            "TRC syntax error: the expression contains an embedded SQL subquery (SELECT).\n"
            "  TRC does not support SQL subqueries or IN clauses — use EXISTS/quantifiers "
            "instead.\n"
            "  Example: instead of\n"
            "    v.StuID IN (SELECT T1.StuID FROM Has_Pet T1 JOIN Pets T2 ON ...)\n"
            "  write\n"
            "    EXISTS hp (Has_Pet(hp) AND hp.StuID = v.StuID AND ...)\n"
            "  (Also remove GROUP BY, HAVING, ORDER BY, LIMIT, and aggregation "
            "functions.)"
        )

    m_agg = _AGGREGATION_IN_TRC_RE.search(trc_text)
    if m_agg:
        keyword = m_agg.group(1) or m_agg.group(2)
        return (
            f"TRC syntax error: {keyword.upper()} is not valid in Tuple Relational Calculus.\n"
            f"  TRC has no GROUP BY, HAVING, ORDER BY, LIMIT, or aggregation functions.\n"
            f"  Remove GROUP BY, HAVING, ORDER BY, LIMIT, and any aggregation "
            f"(COUNT, SUM, AVG, MIN, MAX, DISTINCT) from the TRC expression.\n"
            f"  Aggregation belongs in the primary SQL query over the declared views,\n"
            f"  not inside the TRC expressions that define the views."
        )
    m = _EXISTS_REVERSED_RE.search(trc_text)
    if m:
        rel, var = m.group(2), m.group(3)
        return (
            f"EXISTS syntax error: \"{m.group(0)}\" has the relation name and "
            f"tuple variable swapped.\n"
            f"  Correct form: {m.group(1)} {var} ({rel}({var}) AND <join condition>)\n"
            f"  - The tuple variable goes right after {m.group(1)} (e.g. \"{var}\").\n"
            f"  - The relation atom goes inside the parentheses (e.g. \"{rel}({var})\").\n"
            f"  - Join conditions go inside the parentheses with AND.\n"
            f"  (Raw parse error: {message})"
        )
    if _EXISTS_NO_VAR_RE.search(trc_text):
        return (
            f"EXISTS/FORALL is missing a tuple variable. (remember this is not TRC, use EXISTS with a tuple variable, like \"EXISTS w\")\n"
            f"  The tuple variable goes RIGHT AFTER EXISTS, before the opening '('.\n"
            f"  Instead of:  EXISTS(TableName(var) AND ...)\n"
            f"  Use:         EXISTS var (TableName(var) AND ...)\n"
            f"  (Raw parse error: {message})"
        )
    # Check for dot notation applied to a relation atom: Pets(v).PetID
    if re.search(r'\)\s*\.', trc_text):
        return (
            "TRC syntax error: using dot notation on a relation atom (e.g., Pets(v).PetID).\n"
            "  Relation atoms like Pets(v) cannot be followed by .column — use EXISTS instead:\n"
            "  Instead of:  Pets(v).PetID\n"
            "  Use:         EXISTS p (Pets(p) AND p.PetID = ...)\n"
            f"  (Raw parse error: {message})\n"
            "  Review the TRC grammar examples in the system prompt for correct syntax."
        )
    return message + "\nReview the TRC grammar examples in the system prompt above for correct syntax."


def _explain_trc_compile_error(error: str) -> str:
    """Turn a raw TRC compile error into actionable repair guidance, or '' if no pattern matches."""
    # ── Pre-scan: count each error type across the whole message ──────────────
    # (re.findall is used so the LLM sees ALL instances, not just the first)
    has_misplaced = bool(re.search(
        r"relation atom '([^']+)\(([^)]+)\)' is not a valid range atom here",
        error))
    missing_ranges: list[tuple[str, str]] = re.findall(
        r"quantified variable '([^']+)' has no range atom such as '([^']+)'",
        error)
    misplaced_atoms: list[tuple[str, str]] = re.findall(
        r"relation atom '([^']+)\(([^)]+)\)' is not a valid range atom here",
        error)

    # ═══ Pattern 0a ═══════════════════════════════════════════════════════════
    # P1 + P2 together: a relation atom is not the free variable AND one or more
    # EXISTS are missing range atoms.  Root cause: the LLM swapped which table
    # belongs at the top level vs inside EXISTS.
    if has_misplaced and missing_ranges:
        m_ra = re.search(
            r"relation atom '([^']+)\(([^)]+)\)' is not a valid range atom here: "
            r"variable '([^']+)' is never introduced",
            error)
        if m_ra:
            ra_table, ra_var = m_ra.group(1), m_ra.group(2)
            qv_list = "\n".join(
                f"       \u2022 EXISTS {v} \u2014 needs a range atom like "
                f"TableName({v}) inside the body"
                for v, _ in missing_ranges
            )
            return (
                f"Two related problems in this TRC:\n"
                f"\n"
                f"  1. '{ra_table}({ra_var})' is a bare relation atom at the top\n"
                f"     level but '{ra_var}' is NOT the free variable \u2014 a different\n"
                f"     table's bare range atom was found first.  The compiler uses\n"
                f"     the FIRST bare range atom to pick the free variable;\n"
                f"     every other bare relation atom is rejected.\n"
                f"\n"
                f"  2. {len(missing_ranges)} EXISTS/FORALL quantifier(s) are missing\n"
                f"     their range atom(s).  Their range atoms were probably moved\n"
                f"     to the top level by mistake:\n"
                f"{qv_list}\n"
                f"\n"
                f"  HOW TO FIX:\n"
                f"    \u2022 '{ra_table}({ra_var})' must be the ONLY bare range atom at the\n"
                f"      top level (before any EXISTS), making '{ra_var}' the free\n"
                f"      variable.\n"
                f"    \u2022 Move every other table's range atom inside its EXISTS body\n"
                f"      so each quantified variable has exactly one.\n"
                f"\n"
                f"    Pattern:\n"
                f"      {{ ... | {ra_table}({ra_var}) AND\n"
                f"               EXISTS u (TableForU(u) AND ...) AND ... }}"
            )

    # ═══ Pattern 0b ═══════════════════════════════════════════════════════════
    # Multiple P2s (no P1): several EXISTS bodies missing their range atoms.
    # The existing single-P2 pattern only reports the first one.
    if len(missing_ranges) >= 2:
        qv_list = "\n".join(
            f"       \u2022 EXISTS {v} \u2014 add a range atom such as "
            f"{s} inside the body"
            for v, s in missing_ranges
        )
        return (
            f"{len(missing_ranges)} EXISTS/FORALL quantifiers are missing their "
            f"range atoms:\n"
            f"\n"
            f"{qv_list}\n"
            f"\n"
            f"  Every quantified variable needs exactly one range atom inside "
            f"its body:\n"
            f"    EXISTS v (SomeTable(v) AND condition AND ...)"
        )

    # ═══ Pattern 0c ═══════════════════════════════════════════════════════════
    # Multiple P1s (no P2): several bare relation atoms at wrong scope.
    if len(misplaced_atoms) >= 2:
        ra_list = "\n".join(
            f"       \u2022 {t}({v}) \u2014 not the free variable's table"
            for t, v in misplaced_atoms
        )
        return (
            f"{len(misplaced_atoms)} bare relation atoms are at the top level "
            f"but are not the free variable's table:\n"
            f"\n"
            f"{ra_list}\n"
            f"\n"
            f"  Only the FIRST bare relation atom becomes the free variable's "
            f"range atom.  Move every other one inside an EXISTS body:\n"
            f"    EXISTS v (TableName(v) AND ...)\n"
            f"\n"
            f"  Pattern:\n"
            f"    {{ ... | FreeTable(fv) AND EXISTS u (OtherTable(u) AND ...) AND ... }}"
        )

    # Pattern 1: relation atom 'T(v)' is not a valid range atom here: variable 'v' is never introduced
    m = re.search(
        r"relation atom '([^']+)\(([^)]+)\)' is not a valid range atom here: "
        r"variable '([^']+)' is never introduced",
        error)
    if m:
        table, var = m.group(1), m.group(2)
        return (
            f"Variable '{var}' appears in a bare relation atom '{table}({var})' at the top level "
            f"but was never introduced. Every variable in a relation atom must be introduced "
            f"by exactly one range atom — either as the free variable or via EXISTS.\n"
            f"  To fix: either make this the free variable's range atom, or wrap it as:\n"
            f"    EXISTS {var} ({table}({var}) AND ...)")

    # Pattern 2: quantified variable 'v' has no range atom such as 'V(v)'
    m = re.search(
        r"quantified variable '([^']+)' has no range atom such as '([^']+)'",
        error)
    if m:
        var, suggested = m.group(1), m.group(2)
        return (
            f"Inside 'EXISTS {var} (...)', there is no range atom for '{var}'.\n"
            f"  The variable after EXISTS must match the variable in a range atom inside the parentheses.\n"
            f"  Correct: EXISTS {var} ({suggested} AND ...)\n"
            f"  Wrong:   EXISTS {var} (OtherTable(x) AND ...)  ← range atom is for 'x', not '{var}'")

    # Pattern 3: quantified variable 'v' has multiple range atoms
    m = re.search(
        r"quantified variable '([^']+)' has multiple range atoms \(([^)]+)\)",
        error)
    if m:
        var, tables = m.group(1), m.group(2)
        return (
            f"Inside 'EXISTS {var} (...)', there are multiple range atoms: {tables}.\n"
            f"  Exactly one range atom per quantifier is supported. Remove the extra range atoms.")

    # Pattern 4: relation atom 'T(v)' on already ranged variable 'v'
    m = re.search(
        r"relation atom '([^']+)\(([^)]+)\)' on already ranged variable '([^']+)'",
        error)
    if m:
        table, var = m.group(1), m.group(2)
        return (
            f"Variable '{var}' already has a range atom elsewhere.\n"
            f"  Each variable can have only one range atom. Remove the duplicate "
            f"'{table}({var})' or change the variable name.")

    # Pattern 5: query variable 'v' has no range atom
    m = re.search(
        r"query variable '([^']+)' has no range atom such as '([^']+)'",
        error)
    if m:
        var, suggested = m.group(1), m.group(2)
        return (
            f"The free variable '{var}' has no range atom at the top level.\n"
            f"  Add a bare range atom like '{suggested}' before the pipe.\n"
            f"  Example: {{ ... | {suggested} AND ... }}")

    # Pattern 6: multiple range atoms for query variable 'v'
    m = re.search(
        r"multiple range atoms for query variable '([^']+)' \(([^)]+)\)",
        error)
    if m:
        var, tables = m.group(1), m.group(2)
        return (
            f"The free variable '{var}' has multiple range atoms: {tables}.\n"
            f"  Only one range atom for the free variable is supported. "
            f"Move the others inside EXISTS quantifiers.")

    # Pattern 7: could not determine free variable
    if "could not determine free variable" in error:
        return (
            "Could not determine the free variable.\n"
            "  Ensure exactly one bare range atom (without EXISTS) is present at the top level "
            "before the pipe.\n"
            "  Example: { v.col1, v.col2 | Table(v) AND v.col3 > 0 }")

    # Pattern 8: variable is out of scope (defined by a quantifier but referenced outside it)
    m = re.search(
        r"variable '([^']+)' used in '([^']+)' is not in scope here",
        error)
    if m:
        var = m.group(1)
        ref = m.group(2)
        # Extract the defining-table hint from the new error format
        table_m = re.search(
            r"is defined inside:\s+exists \w+ \(([^)]+)\(\w+\) AND \.\.\.\)",
            error)
        table_name = table_m.group(1) if table_m else var.upper()
        # Check if it's the sibling-scope case (reference inside a quantifier)
        inside_m = re.search(r"\(inside: exists ([^)]+)\)", error)
        sibling_m = re.search(r"SIBLING scopes", error)
        if sibling_m and inside_m:
            inside_var = inside_m.group(1)
            return (
                f"Scoping error: '{var}' is defined by "
                f"'exists {var}({table_name}({var}) AND ...)'\n"
                f"but is referenced from inside 'exists {inside_var}(...)', "
                f"which is a SIBLING scope.\n"
                f"The compiler error above shows exactly how to fix it.\n"
                f"FOLLOW THE COMPILER'S FIX EXAMPLE \u2014 move the "
                f"'exists {inside_var}(...)' clause\n"
                f"INSIDE 'exists {var}(...)'."
            )
        else:
            # Top-level reference (no enclosing quantifier)
            return (
                f"Scoping error: '{var}' is defined inside a quantifier\n"
                f"but referenced at the top-level formula (outside any quantifier).\n"
                f"FOLLOW THE COMPILER'S FIX EXAMPLE \u2014 move the reference to "
                f"'{var}.{ref.split('.')[1]}'\n"
                f"inside 'exists {var}(...)'."
            )

    return ""


def build_starting_trc_skeleton(declared_tables: list[dict]) -> str:
    """Build a starting TRC skeleton for each declared table.

    Each declared table produces a TRC template where output column names
    (before =) come from the declared table spec and source columns are
    placeholders (_.___) the LLM must fill in from the real schema.

    Example output:
      [{"declared_table": "students",
        "trc": "{id = _.___, first_name = _.___, gender = _.___ | ... }"}]
    """
    items = []
    for dt in declared_tables:
        name = dt.get("name", "?")
        intent = dt.get("intent", "")
        columns = dt.get("columns") or {}
        if not columns:
            items.append({
                "declared_table": name,
                "intent": intent,
                "trc": "{_.___ | ... }",
            })
        else:
            proj = ", ".join(f"{col} = _.___" for col in columns)
            items.append({
                "declared_table": name,
                "intent": intent,
                "trc": "{" + proj + " | ... }",
            })
    result = items if len(items) != 1 else items[0]
    return json.dumps(result, indent=2, ensure_ascii=False)


_COLUMN_FIX_MARKER = "*** COPY THIS TRC EXACTLY: ***"


def _extract_declared_table_name(error: str) -> str | None:
    """Extract the declared table name from an error message using all known formats."""
    if not error:
        return None
    for pattern in [
        r"Declared table: (\S+)",
        r"Declared table '(\S+)'",
        r"TRC for '(\S+)'",
        r'compile_error for ([^:"]+)',
        r"view '(\S+)' is invalid",
    ]:
        m = re.search(pattern, error)
        if m:
            return m.group(1).strip().strip("'").strip('"')
    return None


def _is_valid_trc(trc_text: str, previous_error: str | None) -> bool:
    """Whether to preserve a TRC from previous_items when there is no repair target."""
    if not trc_text:
        return False
    if previous_error and "invalid TRC: parse error" in previous_error:
        return False
    return True


def _normalize_trc(trc: str) -> str:
    """Remove whitespace differences for TRC comparison."""
    return re.sub(r'\s+', '', trc)

def _apply_programmatic_fix(error: str, previous_trc_json: str) -> str | None:
    """Extract corrected TRC from a column-mapping error and apply it.

    Returns the fixed JSON string, or None if the error doesn't contain a fix.
    """
    if _COLUMN_FIX_MARKER not in error:
        return None

    # Extract the corrected TRC expression (appears after the marker)
    m = re.search(
        r'\*\*\* COPY THIS TRC EXACTLY: \*\*\*\s*\n\s*(\{.*?\}|$)',
        error, re.DOTALL
    )
    if not m:
        return None
    corrected_trc = m.group(1).strip()

    # Extract the declared_table name from the error
    dt_m = re.search(r'Declared table: (\S+)', error)
    if not dt_m:
        return None  # Can't determine which table to fix

    declared_table = dt_m.group(1)

    try:
        items = json.loads(previous_trc_json)
    except (json.JSONDecodeError, TypeError):
        return None

    corrected_norm = _normalize_trc(corrected_trc)
    for item in items:
        if item.get("declared_table") == declared_table:
            if _normalize_trc(item.get("trc", "")) == corrected_norm:
                return None
            item["trc"] = corrected_trc
            return json.dumps(item, ensure_ascii=False)

    return None


@dataclass(frozen=True)
class TwoAgentConfig:
    schema_token_budget: int = 6_000
    schema_top_k: int | None = None
    sample_rows: int = 3
    evidence_token_budget: int = 2_000
    chars_per_token: float = 3.5
    measure_gpu: bool = True
    params: GenerationParams = field(default_factory=GenerationParams)
    prompt_version: str = "v1"
    max_view_repairs: int = 16

    def estimate_tokens(self, text: str) -> int:
        return int(len(text) / self.chars_per_token) + 1


@dataclass
class _Attempt:
    phase: str
    raw_output: str
    parsed_sql: str | None
    parsed_trc_json: str | None
    problem: str | None
    input_tokens: int
    output_tokens: int
    latency_s: float
    finish_reason: str | None
    prompt: str = ""
    declared_table: str | None = field(default=None)


@dataclass
class _Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    max_single_input: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.max_single_input = max(self.max_single_input, input_tokens)


def _fmt_prompt(messages) -> str:
    parts = []
    parts.append("[")
    for i, m in enumerate(messages):
        comma = "," if i < len(messages) - 1 else ""
        sep = "  "
        # json.dumps properly escapes quotes, backslashes, etc.
        # We then unescape \\n to real newlines so multi-line content
        # renders across multiple lines when _print_phase splits on \\n.
        content_json = json.dumps(m.content, ensure_ascii=False).replace("\\n", "\n")
        parts.append(f'{sep}{{"role": "{m.role}", "content": {content_json}}}{comma}')
    parts.append("]")
    return "\n".join(parts)


class TwoAgentSystem:

    def __init__(self, llm, config, compiler=None):
        self.llm = llm
        self.config = config
        self.compiler = compiler or TRCCompiler()

    @property
    def name(self):
        return "two_agent"

    def _within_budget(self, usage, budget):
        if usage.calls >= budget.max_model_calls:
            return False
        if usage.input_tokens >= budget.max_total_input_tokens:
            return False
        return True

    def _phase_primary(self, question, usage, budget):
        evidence_block = _build_user_evidence(
            question, self.config.evidence_token_budget, self.config.estimate_tokens)
        user_msg = PRIMARY_AGENT_USER.format(
            evidence_block=evidence_block,
            question=question.question.strip(),
        )
        dialect_info = SQLITE_META_NOTE if question.dialect == "sqlite" else ""
        system_prompt = PRIMARY_AGENT_SYSTEM.format(dialect_info=dialect_info)
        messages = [Message("system", system_prompt), Message("user", user_msg)]
        if not self._within_budget(usage, budget):
            return None, None
        try:
            generation = self.llm.generate(messages, self.config.params)
        except LLMError as exc:
            return None, _Attempt("primary", "", None, None, f"llm_error: {exc}",
                                  usage.input_tokens, usage.output_tokens, 0.0, "error")
        usage.add(generation.input_tokens, generation.output_tokens)
        attempt = _Attempt("primary", generation.text, None, None, None,
                           generation.input_tokens, generation.output_tokens,
                           generation.latency_s, generation.finish_reason,
                           prompt=_fmt_prompt(messages))
        parsed = _parse_primary_output(generation.text)
        if parsed is None or not parsed["sql"]:
            attempt.problem = "parse_error"
            return None, attempt
        attempt.parsed_sql = parsed["sql"]
        return parsed, attempt

    def _phase_primary_repair(self, question, previous_output, error, usage, budget):
        dialect_info = SQLITE_META_NOTE if question.dialect == "sqlite" else ""
        system_prompt = PRIMARY_AGENT_SYSTEM.format(dialect_info=dialect_info)
        guided_error = error
        try:
            schema = SchemaIndex.from_tables(table_columns(question.db_path))
            guidance = explain_error(error, previous_output.get("sql", ""), schema)
            if guidance:
                guided_error = f"{error}\n\nHow to fix: {guidance}"
        except Exception:
            pass
        user_msg = PRIMARY_REPAIR_USER.format(
            error=guided_error,
            previous_sql=previous_output.get("sql", ""),
            previous_tables=json.dumps(previous_output.get("declared_tables", [])),
        )
        messages = [Message("system", system_prompt), Message("user", user_msg)]
        if not self._within_budget(usage, budget):
            return None, None
        try:
            generation = self.llm.generate(messages, self.config.params)
        except LLMError as exc:
            return None, _Attempt("primary_repair", "", None, None, f"llm_error: {exc}",
                                  usage.input_tokens, usage.output_tokens, 0.0, "error")
        usage.add(generation.input_tokens, generation.output_tokens)
        attempt = _Attempt("primary_repair", generation.text, None, None, None,
                           generation.input_tokens, generation.output_tokens,
                           generation.latency_s, generation.finish_reason,
                           prompt=_fmt_prompt(messages))
        parsed = _parse_primary_output(generation.text)
        if parsed is None or not parsed["sql"]:
            attempt.problem = "parse_error"
            return None, attempt
        attempt.parsed_sql = parsed["sql"]
        return parsed, attempt

    def _phase_view(self, question, primary_output, usage, budget,
                    previous_error=None, previous_trc_json=None,
                    finished_tables: set[str] | None = None,
                    repair_table: str | None = None):
        # --- Programmatic fallback for column-mapping errors ---
        # When the error already contains the exact corrected TRC, apply it
        # directly without calling the LLM. Faster and more reliable.
        if previous_error and _COLUMN_FIX_MARKER in previous_error and previous_trc_json:
            fixed_item_json = _apply_programmatic_fix(previous_error, previous_trc_json)
            if fixed_item_json is not None:
                try:
                    all_items = json.loads(previous_trc_json)
                    fixed_item = json.loads(fixed_item_json)
                except (json.JSONDecodeError, TypeError):
                    pass
                else:
                    for i, item in enumerate(all_items):
                        if item.get("declared_table") == fixed_item.get("declared_table"):
                            all_items[i] = fixed_item
                            break
                    merged_json = json.dumps(all_items, ensure_ascii=False)
                    trc_items = _parse_trc_json(merged_json)
                    if trc_items is not None:
                        attempt = _Attempt("view", fixed_item_json, None, merged_json, None,
                                           0, 0, 0.0, "programmatic_fix",
                                           prompt=_fmt_prompt([
                                               Message("system", "programmatic column-mapping fix (no LLM call)"),
                                               Message("user", previous_error),
                                           ]), declared_table=fixed_item.get("declared_table"))
                        attempt.parsed_trc_json = merged_json
                        return trc_items, attempt, "programmatic_fix"

        schema_text = _retrieve_schema(question, self.config)
        fk_graph = _render_fk_graph(question.db_path)
        hints = dialect_hints(question.dialect)
        hints_block = f"\n\n{hints}" if hints else ""
        declared_tables = primary_output.get("declared_tables", [])

        # Parse previous TRC JSON to preserve already-working entries during repair
        previous_items: dict[str, dict] = {}
        if previous_trc_json:
            try:
                for item in json.loads(previous_trc_json):
                    previous_items[item["declared_table"]] = item
            except (json.JSONDecodeError, TypeError):
                pass

        # Determine which table the error refers to (for targeted repair).
        # Use the explicitly passed repair_table when available (more reliable
        # than parsing the error string, which may not contain a table name).
        if repair_table is not None:
            repair_table_name: str | None = repair_table
        else:
            repair_table_name = _extract_declared_table_name(previous_error)
        # Track per-table LLM calls for a combined attempt
        total_input_tokens = 0
        total_output_tokens = 0
        raw_outputs: list[str] = []
        combined_items: list[dict] = []
        attempts_list: list[_Attempt] = []
        view_error: str | None = None
        failed_table: str | None = None

        for dt in declared_tables:
            name = dt.get("name", "?")

            if name in (finished_tables or set()) and name in previous_items:
                combined_items.append(previous_items[name])
                continue

            # In repair mode: retry only the failed table, keep others as-is
            if repair_table_name and name != repair_table_name and name in previous_items:
                combined_items.append(previous_items[name])
                continue
            # When no repair target, preserve valid previous TRCs
            if not repair_table_name and name in previous_items and name not in (finished_tables or set()) and _is_valid_trc(previous_items[name].get("trc", ""), previous_error):
                combined_items.append(previous_items[name])
                continue

            # Build single-table skeleton
            single_trc = build_starting_trc_skeleton([dt])
            sys_body = VIEW_AGENT_SYSTEM.format(
                schema=schema_text, fk_graph=fk_graph, dialect_hints_block=hints_block,
                declared_tables=json.dumps(dt),
                starting_trc=single_trc,
            )
            if previous_error:
                repair_sys = VIEW_REPAIR_SYSTEM.format(
                    schema=schema_text, fk_graph=fk_graph,
                    declared_tables=json.dumps(dt),
                )
                prev_trc = previous_items.get(name, {}).get("trc", "unknown")
                guided_error = previous_error
                guidance = _explain_trc_compile_error(previous_error)
                if guidance:
                    guided_error = f"{previous_error}\n\nHow to fix: {guidance}"
                user_msg = VIEW_REPAIR_USER.format(error=guided_error, previous_trc=prev_trc, declared_intent=dt.get("intent", ""))
                messages = [Message("system", repair_sys), Message("user", user_msg)]
            else:
                messages = [Message("system", sys_body),
                            Message("user", f"Write the TRC expression for table '{name}'.")]
            if not self._within_budget(usage, budget):
                view_error = "budget_exhausted"
                failed_table = name
                break

            try:
                generation = self.llm.generate(messages, self.config.params)
            except LLMError as exc:
                if combined_items:
                    combined_json = json.dumps(combined_items)
                    attempt = _Attempt("view", combined_json, None, combined_json, None,
                                       usage.input_tokens, usage.output_tokens, 0.0, "partial",
                                       prompt=_fmt_prompt(messages))
                    attempt.parsed_trc_json = combined_json
                    attempt.problem = f"llm_error on table '{name}': {exc}"
                    return combined_items, attempts_list, None
                return None, _Attempt("view", "", None, None, f"llm_error: {exc}",
                                      usage.input_tokens, usage.output_tokens, 0.0, "error",
                                      prompt=_fmt_prompt(messages), declared_table=name), None

            usage.add(generation.input_tokens, generation.output_tokens)
            total_input_tokens += generation.input_tokens
            total_output_tokens += generation.output_tokens
            raw_outputs.append(generation.text)

            table_trc_items = _parse_trc_json(generation.text)
            if table_trc_items is None or len(table_trc_items) == 0:
                attempt = _Attempt("view", generation.text, None, generation.text, None,
                                   generation.input_tokens, generation.output_tokens,
                                   generation.latency_s, generation.finish_reason,
                                   prompt=_fmt_prompt(messages), declared_table=name)
                attempt.parsed_trc_json = generation.text
                attempt.problem = "parse_error"
                # Fall back to previous entry so the full set of tables is preserved.
                # Without this, _compile_and_execute would only process the working
                # tables and exit successfully, silently dropping the failed table.
                if name in previous_items:
                    combined_items.append(previous_items[name])
                attempts_list.append(attempt)
                combined_json = json.dumps(combined_items)
                combined_raw = "\n\n".join(raw_outputs) if raw_outputs else ""
                combined_attempt = _Attempt("view", combined_raw, None, combined_raw, None,
                                           total_input_tokens, total_output_tokens,
                                           0.0, "stop", prompt=_fmt_prompt(messages))
                combined_attempt.parsed_trc_json = combined_json
                combined_attempt.problem = f"parse_error on table '{name}'"
                return combined_items, [combined_attempt] + attempts_list, None

            combined_items.append(table_trc_items[0])
            attempt = _Attempt("view", generation.text, None, generation.text, None,
                               generation.input_tokens, generation.output_tokens,
                               generation.latency_s, generation.finish_reason,
                               prompt=_fmt_prompt(messages), declared_table=name)
            attempt.parsed_trc_json = generation.text
            attempts_list.append(attempt)

        # Build combined attempt from all per-table outputs
        combined_raw = "\n\n".join(raw_outputs) if raw_outputs else ""
        combined_json = json.dumps(combined_items)
        attempt = _Attempt("view", combined_raw, None, combined_raw, None,
                           total_input_tokens, total_output_tokens,
                           0.0, "stop", prompt="")
        attempt.parsed_trc_json = combined_json
        if view_error == "budget_exhausted" and not combined_items:
            return None, None, "budget_exhausted"
        if view_error:
            return combined_items, attempts_list, view_error
        return combined_items, attempts_list, None

    def _compile_and_execute(self, question, primary_sql, trc_items, declared_tables_spec=None,
                             skip_validation: set[str] | None = None,
                             sql_timeout_s: float = 30.0):
        views = []
        updated_sql = primary_sql
        real_cols = table_columns(question.db_path)
        trc_by_view: dict[str, str] = {}
        skip = skip_validation or set()
        declared_table = None
        if not trc_items:
            return None, views, "no_views_created", None, updated_sql
        for item in trc_items:
            declared_table = item["declared_table"]
            clean_name = _make_view_name(declared_table)
            updated_sql = re.sub(
                rf'\b{re.escape(declared_table)}\b',
                clean_name,
                updated_sql,
            )
            if declared_table in skip:
                trc = TRCExpression(text=item["trc"], free_vars=[])
                try:
                    view_sql = self.compiler.compile(trc, clean_name)
                except TRCCompilationError as exc:
                    return None, views, f"compile_error for {declared_table}: {exc}", declared_table, None
                select_match = re.search(r"AS\s*\n?(.*)", view_sql, re.DOTALL)
                select_part = select_match.group(1).strip() if select_match else view_sql
                vd = ViewDefinition(name=clean_name, sql=select_part)
                trc_by_view[clean_name] = item["trc"]
                views.append(vd)
                continue

            trc_text = item["trc"]
            trc_text = re.sub(r'\s+IS\s+NOT\s+NULL\b', ' != NULL', trc_text, flags=re.IGNORECASE)
            trc_text = re.sub(r'\s+IS\s+NULL\b', ' = NULL', trc_text, flags=re.IGNORECASE)
            # Detect placeholder tokens the model copied verbatim instead of replacing
            if '...' in trc_text:
                return None, views, (
                    f"TRC for '{declared_table}' contains the literal placeholder '...'.\n"
                    "The skeleton shows '...' ONLY AS A HINT for where to add\n"
                    "conditions.  '...' IS NOT VALID TRC SYNTAX!!!\n"
                    "DELETE THE '...' — output real TRC conditions instead!"
                ), declared_table, None
            try:
                tree = self.compiler._parse(trc_text)
            except TRCCompilationError as exc:
                return None, views, _explain_trc_parse_error(trc_text, f"invalid TRC for '{declared_table}': {exc}"), declared_table, None
            proj = tree.children[1]

            # Parse projection items using the shared compiler method
            proj_items = TRCCompiler.parse_projection_items(proj, None)
            has_projection = proj_items is not None

            # Determine real table from range atom
            real_table = None
            if has_projection:
                qname_node = _find_relation_node(tree.children[3])
                if qname_node is not None:
                    parts = [c.value for c in qname_node.children if isinstance(c, Token) and c.type != "DBLCOLON"]
                    if parts:
                        real_table = parts[0]

            if declared_tables_spec is not None:
                spec = next((t for t in declared_tables_spec if t.get("name") == declared_table), None)
                if spec and spec.get("columns"):
                    if not has_projection:
                        cols = list(spec["columns"].keys())
                        err = (f"TRC for '{declared_table}' must use column projection. "
                               f"Use {{ v.{cols[0]} | RealTable(v) AND ... }} "
                               f"instead of {{ v | RealTable(v) AND ... }}")
                        return None, views, err, declared_table, None

                    if real_table is None:
                        real_names = sorted(real_cols.keys())
                        err = (
                            f"TRC for '{declared_table}' is missing a top-level range atom.\n"
                            f"  The free tuple variable must have a relation atom "
                            f"at the top level of the formula,\n"
                            f"  before any EXISTS/FORALL quantifiers.\n"
                            f"  Example: {{ col = v.real_col | RealTable(v) AND EXISTS ... }}\n"
                            f"  Available real tables: {real_names}\n"
                            f"  Without the top-level range atom for 'v',"
                            f" there is no table to validate projection columns against."
                        )
                        return None, views, err, declared_table, None

                    available = set(real_cols.get(_resolve_table(real_table, real_cols) or "", [])) if real_table else set()
                    wanted = set(spec["columns"].keys())
                    projected_aliases = {alias for alias, _, _ in proj_items}
                    projected_sources = {source for _, _, source in proj_items}

                    # Build var→table map from ALL relation atoms (including inside EXISTS/FORALL)
                    # so we can detect undefined tuple variables before generating column errors.
                    all_relation_atoms = _collect_relation_atoms(tree.children[3])
                    var_table_map: dict[str, str] = {}
                    for table_name_, var_name_ in all_relation_atoms:
                        var_table_map[var_name_] = table_name_

                    # Check for multiple bare range atoms at the top level
                    # (only ONE bare range atom is allowed — the free variable's table;
                    #  every other table must be introduced via EXISTS/FORALL)
                    top_level_atoms = _collect_top_level_relation_atoms(tree.children[3])
                    if len(top_level_atoms) >= 2:
                        first = top_level_atoms[0]
                        rest = top_level_atoms[1:]
                        rest_str = ", ".join(f"'{t}({v})'" for t, v in rest)
                        rest_fix_lines = "\n".join(
                            f"    EXISTS {v} ({t}({v}) AND {first[1]}.<join_col> = {v}.<join_col>)"
                            for t, v in rest
                        )
                        err = (
                            f"Multiple bare range atoms at the top level: "
                            f"'{first[0]}({first[1]})' (free variable) AND {rest_str}.\n"
                            f"  Only ONE bare range atom is allowed at the top level "
                            f"(the free variable's table).\n"
                            f"  All other tables MUST be introduced via EXISTS quantifiers.\n"
                            f"  Example pattern to follow:\n"
                            f"    {{ ... | {first[0]}({first[1]}) AND\n"
                            f"{rest_fix_lines} }}\n"
                            f"  Declared table: {declared_table}\n"
                            f"  Current TRC: {trc_text}"
                        )
                        return None, views, err, declared_table, None

                    # Check each projection item's source column exists in real table
                    for alias, tuple_var, source in proj_items:
                        # First: is the tuple variable defined by a range atom?
                        var_table = var_table_map.get(tuple_var)
                        if var_table is None:
                            sug_table, sug_col = _suggest_table_col(source, real_cols)
                            tip = ""
                            if sug_table:
                                tip = (
                                    f" (column '{source}' exists in table "
                                    f"'{sug_table}'; add '{sug_table}({tuple_var})' "
                                    f"to the formula)"
                                )
                            defined_vars = sorted(var_table_map.keys())
                            err = (
                                f"Tuple variable '{tuple_var}' used in "
                                f"projection '{alias} = {tuple_var}.{source}' "
                                f"is not defined by any range atom.{tip}\n"
                                f"  Declared table: {declared_table}\n"
                                f"  Defined tuple variables in formula: "
                                f"{defined_vars}\n"
                                f"  Current TRC: {trc_text}"
                            )
                            return None, views, err, declared_table, None

                        # Second: check if the source column exists in the variable's table
                        resolved_var_table = _resolve_table(var_table, real_cols)
                        var_available = set(real_cols.get(resolved_var_table or "", []))
                        if source not in var_available:
                            all_tables = _all_relation_tables(tree.children[3])
                            all_cols = set()
                            for tn in all_tables:
                                resolved_tn = _resolve_table(tn, real_cols)
                                if resolved_tn:
                                    all_cols.update(real_cols[resolved_tn])
                            if source not in all_cols:
                                sug_table, sug_col = _suggest_table_col(source, real_cols)
                                # Build full corrected TRC with the copy-exactly marker
                                # Use only the declared table's wanted columns where possible.
                                # When no wanted column is mapped, fall back unfiltered so
                                # the suggestion stays valid TRC and stuck detection works.
                                corrected_proj_parts = []
                                corrected_table = real_table
                                proj_map = {a: s for a, _, s in proj_items if a in wanted}
                                any_mapped = False
                                for c in sorted(wanted):
                                    if proj_map.get(c) == source and sug_col:
                                        corrected_proj_parts.append(f"{c} = v.{sug_col}")
                                        any_mapped = True
                                        if sug_table and sug_table != real_table:
                                            corrected_table = sug_table
                                    elif c in proj_map:
                                        src = proj_map[c]
                                        any_mapped = True
                                        if c != src:
                                            corrected_proj_parts.append(f"{c} = v.{src}")
                                        else:
                                            corrected_proj_parts.append(f"v.{src}")
                                if not any_mapped:
                                    for a, _expr_node, s in proj_items:
                                        if s == source and sug_col:
                                            corrected_proj_parts.append(f"{a} = v.{sug_col}")
                                        elif a != s:
                                            corrected_proj_parts.append(f"{a} = v.{s}")
                                        else:
                                            corrected_proj_parts.append(f"v.{s}")

                                pipe = tree.children[2]
                                if hasattr(pipe, 'column'):
                                    pipe_idx = pipe.column - 1
                                    pred_text = trc_text[pipe_idx + 1:].strip()
                                    if pred_text.endswith('}'):
                                        pred_text = pred_text[:-1].strip()
                                else:
                                    pred_text = "..."

                                corrected_trc = "{" + ", ".join(corrected_proj_parts) + " | " + pred_text + "}"
                                if corrected_table != real_table:
                                    corrected_trc = corrected_trc.replace(f"{real_table}(", f"{corrected_table}(", 1)

                                resolved_ct = _resolve_table(corrected_table, real_cols)
                                avail_cols = sorted(real_cols.get(resolved_ct, set())) if resolved_ct else []

                                # Validate that all projected source columns in the corrected TRC
                                # actually exist in the corrected table before attaching the marker.
                                corrected_sources = set()
                                for part in corrected_proj_parts:
                                    m = re.search(r'v\.(\w+)', part)
                                    if m:
                                        corrected_sources.add(m.group(1))
                                all_sources_valid = (
                                    bool(corrected_sources)
                                    and corrected_sources.issubset(set(avail_cols))
                                )
                                marker_line = (
                                    f"  *** COPY THIS TRC EXACTLY: ***\n"
                                    if all_sources_valid else ""
                                )
                                err = (f"The column '{source}' is not in table '{var_table}' "
                                       f"(mapped to tuple '{tuple_var}'), try using a different table "
                                       f"or including another table using in addition "
                                       f"to the current tables. To do so you MUST use 'exists v ( TableName(v) ... )'.\n"
                                       f"  Declared table: {declared_table}\n"
                                       f"{marker_line}"
                                       f"  {corrected_trc}\n"
                                       f"  (Available columns in {corrected_table}: {avail_cols})")
                                return None, views, err, declared_table, None

                    # Check that all declared columns are covered by projected aliases
                    missing = wanted - projected_aliases
                    if missing:
                        # Build best-match renames for each missing declared column
                        fixes = []
                        for c in sorted(missing):
                            best_col = sorted(available)[0] if available else c
                            best_score = 0.0
                            for avail in available:
                                score = difflib.SequenceMatcher(None, c.lower(), avail.lower()).ratio()
                                if score > best_score:
                                    best_col, best_score = avail, score
                            fixes.append((c, best_col))

                        # Extract predicate from original TRC using PIPE token position
                        pipe = tree.children[2]
                        if hasattr(pipe, 'column'):
                            pipe_idx = pipe.column - 1  # Token column is 1-indexed
                            pred_text = trc_text[pipe_idx + 1:].strip()
                            if pred_text.endswith('}'):
                                pred_text = pred_text[:-1].strip()
                        else:
                            pred_text = "..."

                        # Build projection strings
                        # Only include projection items that the declared table asked for
                        current_parts = []
                        for alias, _, source in proj_items:
                            if alias not in wanted:
                                continue  # skip undeclared columns
                            if alias != source:
                                current_parts.append(f"{alias} = v.{source}")
                            else:
                                current_parts.append(f"v.{source}")
                        corrected_parts = [f"{c} = v.{col}" for c, col in fixes] + current_parts
                        corrected_trc = "{" + ", ".join(corrected_parts) + " | " + pred_text + "}"

                        # Only include the copy-exactly marker when ALL fix mappings
                        # are strong (score >= 0.5). For low-score matches the suggestion
                        # is too unreliable to auto-apply; let the LLM pick the right column.
                        min_fix_score = min(
                            difflib.SequenceMatcher(None, c.lower(), col.lower()).ratio()
                            for c, col in fixes
                        )
                        if min_fix_score >= 0.5:
                            missing_labels = ", ".join(f"'{m}'" for m in sorted(missing))
                            err = (f"Declared table '{declared_table}' requires column(s) {missing_labels}"
                                   f" and {'they need' if len(missing) > 1 else 'it needs'} to be added to the TRC.\n"
                                   f"  Real table: {real_table}\n"
                                   f"  *** COPY THIS TRC EXACTLY: ***\n"
                                   f"  {corrected_trc}\n"
                                   f"  (Available columns in {real_table}: {sorted(available)})")
                        else:
                            suggested = ", ".join(f"{c}=v.{col}" for c, col in fixes)
                            missing_labels = ", ".join(f"'{m}'" for m in sorted(missing))
                            err = (f"Declared table '{declared_table}' requires column(s) {missing_labels}"
                                   f" and {'they need' if len(missing) > 1 else 'it needs'} to be added to the TRC.\n"
                                   f"  Real table: {real_table}\n"
                                   f"  (Available columns in {real_table}: {sorted(available)})\n"
                                   f"  Suggested mapping (score too low to auto-apply): {{{suggested}}}")
                        return None, views, err, declared_table, None


                    # Check for extra projections not in declared table
                    extra = projected_aliases - wanted
                    if extra:
                        err = (f"TRC for '{declared_table}' projects columns {extra} "
                               f"that are not declared in the table spec. "
                               f"Declared columns: {wanted}")
                        return None, views, err, declared_table, None

            # Validate columns and tables referenced in the TRC formula body
            # (conditions, comparisons, join predicates — everything after the |)
            body_errors = _validate_trc_body_columns(tree, real_cols, declared_table)
            if body_errors:
                err = (f"TRC for '{declared_table}' has invalid references in the formula body:\n"
                       + "\n".join(f"  - {e}" for e in body_errors))

                # Append FK path hints for each referenced table to help the
                # agent fix ID-name guess errors (e.g. 'ml.MakeId' doesn't exist
                # in model_list; show available FK paths so the agent sees the
                # real join column).
                relation_atoms = _collect_relation_atoms(tree.children[3])
                var_table_map_fk_b: dict[str, str] = {}
                for tn_b, vn_b in relation_atoms:
                    resolved_b = _resolve_table(tn_b, real_cols)
                    if resolved_b:
                        var_table_map_fk_b[vn_b] = resolved_b
                try:
                    fk_map_b, rev_fk_map_b = _build_fk_map(question.db_path)
                    extra_fk_hints: list[str] = []
                    for vn_b, tn_b in var_table_map_fk_b.items():
                        fk_paths = fk_map_b.get(tn_b, ())
                        rev_paths = rev_fk_map_b.get(tn_b, ())
                        if fk_paths:
                            extra_fk_hints.append(
                                f"  FK paths from '{tn_b}' ({vn_b}): "
                                + "; ".join(f"{vn_b}.{fc} → {rt}.{rc}"
                                            for fc, rt, rc in fk_paths))
                        if rev_paths:
                            extra_fk_hints.append(
                                f"  Tables that reference '{tn_b}' ({vn_b}): "
                                + "; ".join(f"{ft}.{ffc} → {vn_b}.{rc}"
                                            for rc, ft, ffc in rev_paths))
                    if extra_fk_hints:
                        err += "\n" + "\n".join(extra_fk_hints)
                except Exception:
                    pass  # FK hints are best-effort

                return None, views, err, declared_table, None

            # ⛔ PROGRAMMATIC FK VALIDATION: check every cross-variable equality
            # (=) against the declared FOREIGN KEYs in the DDL.  This catches the
            # common mistake of joining two "Id"-named columns from different tables
            # that have no FK relationship, e.g. car_makers.Id = car_names.MakeId.
            relation_atoms = _collect_relation_atoms(tree.children[3])
            var_table_map_fk: dict[str, str] = {}
            for tn, vn in relation_atoms:
                resolved = _resolve_table(tn, real_cols)
                if resolved:
                    var_table_map_fk[vn] = resolved
            fk_error = _validate_fk_joins(tree, question.db_path, var_table_map_fk, declared_table)
            if fk_error:
                return None, views, fk_error, declared_table, None

            trc = TRCExpression(text=trc_text, free_vars=[])
            try:
                view_sql = self.compiler.compile(trc, clean_name)
            except TRCCompilationError as exc:
                return None, views, f"compile_error for {declared_table}: {exc}", declared_table, None
            select_match = re.search(r"AS\s*\n?(.*)", view_sql, re.DOTALL)
            select_part = select_match.group(1).strip() if select_match else view_sql
            vd = ViewDefinition(name=clean_name, sql=select_part)
            trc_by_view[clean_name] = item["trc"]
            views.append(vd)
        if not views:
            return None, views, "no_views_created", declared_table, None

        # Three-phase execution: create & test views, then run the main query
        verdict = check_read_only(updated_sql)
        if not verdict.ok:
            return ExecResult(Status.UNSAFE_SQL, error=verdict.reason), views, None, None, updated_sql

        connection = _connect_read_only(Path(question.db_path))
        try:
            _install_deadline(connection, sql_timeout_s)

            # Phase A — create and test each view individually
            try:
                _create_views(connection, views)
            except (sqlite3.Error, ValueError) as exc:
                return None, views, f"view creation failed: {exc}", declared_table, None

            for vd in views:
                try:
                    connection.execute(f'SELECT * FROM "{vd.name}" LIMIT 1')
                except sqlite3.Error as exc:
                    return None, views, f"view '{vd.name}' is invalid:\n  TRC: {trc_by_view.get(vd.name, '')}\n  SQL: {vd.sql}\n  Error: {exc}", declared_table, None

            # Phase B — execute the main query
            try:
                cursor = connection.execute(verdict.sql)
                rows = cursor.fetchmany(100_001)
            except sqlite3.Error as exc:
                status = _classify_error(exc)
                return ExecResult(status, error=str(exc)), views, None, None, updated_sql

            # Phase C — build ExecResult
            columns = tuple(d[0] for d in (cursor.description or ()))
            result = ExecResult(
                Status.EXECUTED,
                columns=columns,
                rows=tuple(tuple(r) for r in rows[:100_000]),
                truncated=len(rows) > 100_000,
            )
            return result, views, None, None, updated_sql
        finally:
            connection.close()

    def predict(self, question, budget):
        started = time.monotonic()
        usage = _Usage()
        final_sql = None
        error_message = None
        status = Status.EXECUTED
        trc_items = None
        views = []
        compile_error = None
        max_repairs = min(self.config.max_view_repairs, budget.max_model_calls - 1)

        with GpuPeakSampler(enabled=self.config.measure_gpu) as gpu:
            attempts = []
            primary_output = None
            for main_i in range(max_repairs + 1):
                if main_i == 0:
                    primary_output, primary_attempt = self._phase_primary(question, usage, budget)
                else:
                    primary_output, primary_attempt = self._phase_primary_repair(
                        question, primary_output, error_message or "", usage, budget)

                if primary_attempt:
                    attempts.append(primary_attempt)
                if primary_output is None:
                    stop = getattr(primary_attempt, "problem", None) or "budget_exhausted"
                    s = Status.SYSTEM_ERROR if stop and "llm_error" in stop else Status.PARSE_ERROR
                    status = s
                    error_message = stop
                    break

                if not primary_output.get("declared_tables", []):
                    result = run_query(question.db_path, primary_output["sql"], ())
                    if result.status == Status.EXECUTED:
                        final_sql = primary_output["sql"]
                        status = Status.EXECUTED
                        break
                    error_message = result.error
                    status = result.status
                    if primary_attempt:
                        primary_attempt.problem = result.error
                    continue

                trc_items = None
                compile_error = None
                updated_sql = None
                failing_declared_table = None
                last_trc_json = None
                last_trc_json_raw = None  # raw TRC JSON (with whitespace) for repair context
                stuck_count = 0
                finished_tables: set[str] = set()
                for repair_i in range(max_repairs + 1):
                    prev_err = compile_error if repair_i > 0 else None
                    prev_json = last_trc_json_raw if repair_i > 0 and last_trc_json_raw else None
                    trc_items, view_attempt, view_err = self._phase_view(
                        question, primary_output, usage, budget,
                        previous_error=prev_err, previous_trc_json=prev_json,
                        finished_tables=finished_tables,
                        repair_table=failing_declared_table if repair_i > 0 else None)
                    if view_err == "budget_exhausted":
                        error_message = "budget exhausted"
                        break
                    if view_attempt:
                        if isinstance(view_attempt, list):
                            attempts.extend(view_attempt)
                        else:
                            if prev_err and view_attempt and not view_attempt.problem:
                                view_attempt.problem = f"repair for: {prev_err}"
                            attempts.append(view_attempt)

                    if trc_items is None:
                        if isinstance(view_attempt, list):
                            first_va = view_attempt[0] if view_attempt else None
                            va_for_check = first_va
                        else:
                            va_for_check = view_attempt
                        if view_attempt and "llm_error" in (va_for_check.problem or ""):
                            status = Status.SYSTEM_ERROR
                            error_message = view_attempt.problem
                            break
                        compile_error = view_attempt.problem if view_attempt else "parse_error"
                        if repair_i == max_repairs:
                            status = Status.PARSE_ERROR
                            error_message = "view_agent_parse_failure"
                        continue
                    # Stuck detection: break if model keeps returning identical TRC.
                    # Normalize each TRC (strip whitespace) so that whitespace-only
                    # differences don't reset the counter or mask real repetition.
                    def _sig(items):
                        return json.dumps(
                            [{"declared_table": it.get("declared_table"),
                              "trc": _normalize_trc(it.get("trc", ""))}
                             for it in items], sort_keys=True)
                    cur_sig = _sig(trc_items)
                    if cur_sig == last_trc_json:
                        stuck_count += 1
                    else:
                        stuck_count = 0
                    last_trc_json = cur_sig
                    last_trc_json_raw = json.dumps(trc_items)  # preserve original whitespace for repair context
                    if stuck_count >= 4:
                        status = Status.COMPILE_ERROR
                        error_message = (
                            f"view_agent_repeated_identical_output: "
                            f"{compile_error or 'parse error'}")
                        # Mark the stuck attempts so their problem field is not None.
                        for va in (view_attempt if isinstance(view_attempt, list) else [view_attempt]):
                            if va and not va.problem:
                                va.problem = error_message
                        break

                    # Reorder so the table being repaired is checked first.
                    # This ensures _compile_and_execute's "first error" return
                    # is about the table the agent is currently working on.
                    if trc_items and failing_declared_table:
                        for i, item in enumerate(trc_items):
                            if item.get("declared_table") == failing_declared_table and i > 0:
                                trc_items[0], trc_items[i] = trc_items[i], trc_items[0]
                                break

                    exec_result, views, compile_error, failing_declared_table, updated_sql = self._compile_and_execute(
                        question, primary_output["sql"], trc_items,
                        declared_tables_spec=primary_output.get("declared_tables"),
                        skip_validation=finished_tables,
                        sql_timeout_s=budget.sql_timeout_s)
                    if compile_error:
                        # Find the attempt that corresponds to the failing table,
                        # not just the last one (which may be a different table).
                        if attempts and failing_declared_table:
                            matched = False
                            for a in reversed(attempts):
                                if a.phase == "view" and a.declared_table == failing_declared_table:
                                    a.problem = compile_error
                                    matched = True
                                    break
                            if not matched and attempts and attempts[-1].phase == "view":
                                attempts[-1].problem = compile_error
                        if repair_i == max_repairs:
                            status = Status.COMPILE_ERROR
                            error_message = compile_error
                        continue
                    finished_tables.update(item["declared_table"] for item in trc_items)
                    break

                if compile_error or trc_items is None:
                    return self._result(question, usage, attempts, updated_sql or primary_output.get("sql"),
                                        status, error_message, [{"name": v.name, "sql": v.sql} for v in views], started, gpu.peak_mb)

                if exec_result.status == Status.EXECUTED:
                    final_sql = updated_sql
                    status = Status.EXECUTED
                    break
                error_message = exec_result.error
                status = exec_result.status
                if attempts and attempts[-1].phase == "view":
                    attempts[-1].problem = exec_result.error

            final_view_dicts = [{"name": v.name, "sql": v.sql} for v in views]

        return self._result(question, usage, attempts, final_sql, status,
                            error_message, final_view_dicts, started, gpu.peak_mb)

    def _result(self, question, usage, attempts, sql, status,
                error_message, views, started, peak_gpu_mb):
        return PredictionResult(
            question_id=question.question_id,
            db_id=question.db_id,
            system_name=self.name,
            generated_sql=sql,
            status=status,
            model_calls=usage.calls,
            retry_count=max(0, usage.calls - 1),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            max_input_tokens_single_call=usage.max_single_input,
            wall_time_s=time.monotonic() - started,
            peak_gpu_memory_mb=peak_gpu_mb,
            intermediate_artifacts={
                "version": TWO_AGENT_PROMPT_VERSION,
                "views": views,
                "attempts": [asdict(a) for a in attempts],
            },
            error_message=error_message,
        )
