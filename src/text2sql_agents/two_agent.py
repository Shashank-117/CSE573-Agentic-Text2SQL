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
            f"EXISTS/FORALL is missing a tuple variable.\n"
            f"  Correct form: EXISTS d (Relation(d) AND condition)\n"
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
                    finished_tables: set[str] | None = None):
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

        # Determine which table the error refers to (for targeted repair)
        repair_table: str | None = _extract_declared_table_name(previous_error)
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
            if repair_table and name != repair_table and name in previous_items:
                combined_items.append(previous_items[name])
                continue
            # When no repair target, preserve valid previous TRCs
            if not repair_table and name in previous_items and name not in (finished_tables or set()) and _is_valid_trc(previous_items[name].get("trc", ""), previous_error):
                combined_items.append(previous_items[name])
                continue

            # Build single-table skeleton
            single_trc = build_starting_trc_skeleton([dt])
            sys_body = VIEW_AGENT_SYSTEM.format(
                schema=schema_text, dialect_hints_block=hints_block,
                declared_tables=json.dumps(dt),
                starting_trc=single_trc,
            )
            if previous_error:
                repair_sys = VIEW_REPAIR_SYSTEM.format(
                    schema=schema_text,
                    declared_tables=json.dumps(dt),
                )
                prev_trc = previous_items.get(name, {}).get("trc", "unknown")
                user_msg = VIEW_REPAIR_USER.format(error=previous_error, previous_trc=prev_trc, declared_intent=dt.get("intent", ""))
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
                return None, attempt, None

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
                             skip_validation: set[str] | None = None):
        views = []
        updated_sql = primary_sql
        real_cols = table_columns(question.db_path) if declared_tables_spec else {}
        trc_by_view: dict[str, str] = {}
        skip = skip_validation or set()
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
                    return None, views, f"compile_error for {declared_table}: {exc}", declared_table, declared_table, None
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
                ), None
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

                    # Check each projection item's source column exists in real table
                    for alias, _, source in proj_items:
                        if source not in available:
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
                                    if c == source and sug_col:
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
                                if any_mapped:
                                    corrected_trc = corrected_trc[:-1] + "}"
                                if corrected_table != real_table:
                                    corrected_trc = corrected_trc.replace(f"{real_table}(", f"{corrected_table}(", 1)

                                resolved_ct = _resolve_table(corrected_table, real_cols)
                                avail_cols = sorted(real_cols.get(resolved_ct, set())) if resolved_ct else []
                                err = (f"source column '{source}' not found in table {real_table}.\n"
                                       f"  Declared table: {declared_table}\n"
                                       f"  *** COPY THIS TRC EXACTLY: ***\n"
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
                            corrected_trc = corrected_trc[:-1] + "}"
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
            _install_deadline(connection, 30.0)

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
                last_trc_json = None
                stuck_count = 0
                finished_tables: set[str] = set()
                for repair_i in range(max_repairs + 1):
                    prev_err = compile_error if repair_i > 0 else None
                    prev_json = last_trc_json if repair_i > 0 and last_trc_json else None
                    trc_items, view_attempt, view_err = self._phase_view(
                        question, primary_output, usage, budget,
                        previous_error=prev_err, previous_trc_json=prev_json,
                             finished_tables=finished_tables)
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
                    if stuck_count >= 4:
                        status = Status.COMPILE_ERROR
                        error_message = (
                            f"view_agent_repeated_identical_output: "
                            f"{compile_error or 'parse error'}")
                        break

                    # Reorder so the table being repaired is checked first.
                    # This ensures _compile_and_execute's "first error" return
                    # is about the table the agent is currently working on.
                    if trc_items and prev_err:
                        dt_m = re.search(r"Declared table: (\S+)", prev_err)
                        if dt_m:
                            repair_name = dt_m.group(1)
                            for i, item in enumerate(trc_items):
                                if item.get("declared_table") == repair_name and i > 0:
                                    trc_items[0], trc_items[i] = trc_items[i], trc_items[0]
                                    break

                    exec_result, views, compile_error, failing_declared_table, updated_sql = self._compile_and_execute(
                        question, primary_output["sql"], trc_items,
                        declared_tables_spec=primary_output.get("declared_tables"),
                        skip_validation=finished_tables)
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
