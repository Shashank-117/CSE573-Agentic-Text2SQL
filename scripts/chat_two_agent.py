#!/usr/bin/env python3
"""Interactive conversational testing for the two-phase Text2SQL agent."""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from text2sql_eval.contracts import Budget, QuestionInput
from text2sql_eval.sandbox import ViewDefinition, run_query
from text2sql_llm import OpenAICompatibleClient, ScriptedLLM
from text2sql_llm.client import GenerationParams, Message

from text2sql_agents import TwoAgentConfig, TwoAgentSystem

# Rich console (auto-detects TTY for colour / fallback)
console = Console()


def _build_offline_system() -> TwoAgentSystem:
    primary = (
        "```\n"
        "INTENT: Find active employees per department and count them\n"
        "SQL: SELECT d.dept_name, COUNT(*) AS employee_count\n"
        "FROM staff s JOIN dept d ON s.dept_id = d.dept_id\n"
        "WHERE s.status = 'A'\n"
        "GROUP BY d.dept_name\n"
        'DECLARED_TABLES: [{"name": "staff", '
        '"columns": {"staff_id": "INT", "dept_id": "INT", "status": "TEXT"}}, '
        '{"name": "dept", '
        '"columns": {"dept_id": "INT", "dept_name": "TEXT"}}]\n'
        "```"
    )
    view = json.dumps([
        {"declared_table": "emp_view", "trc": "{ s | staff(s) }"},
        {"declared_table": "dep_view", "trc": "{ d | dept(d) }"},
    ])
    responses = [primary, view, primary, view]
    return TwoAgentSystem(
        ScriptedLLM(responses),
        TwoAgentConfig(measure_gpu=False),
    )


def _build_live_system(base_url: str, model: str) -> TwoAgentSystem:
    llm = OpenAICompatibleClient(base_url=base_url, model=model)
    return TwoAgentSystem(llm, TwoAgentConfig(measure_gpu=False))


def _ensure_test_db(db_path: str | None) -> str:
    if db_path and Path(db_path).is_file():
        return str(Path(db_path).resolve())
    if db_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False)
        db_path = tmp.name
        tmp.close()
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE dept (dept_id INTEGER PRIMARY KEY, dept_name TEXT);
        CREATE TABLE staff (staff_id INTEGER PRIMARY KEY, dept_id INTEGER,
                            status TEXT,
                            FOREIGN KEY (dept_id) REFERENCES dept(dept_id));
        INSERT INTO dept VALUES (1, 'Sales'), (2, 'Eng');
        INSERT INTO staff VALUES (1, 1, 'A'), (2, 1, 'T'),
                                 (3, 2, 'A'), (4, 2, 'A');
    """)
    conn.commit()
    conn.close()
    return str(Path(db_path).resolve())


def _format_schema(db_path: str) -> str:
    try:
        uri = f"file:{db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
            " AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        lines = [f"Database: {db_path} ({len(tables)} tables)"]
        for (tname,) in tables:
            cols = conn.execute(f'PRAGMA table_info("{tname}")').fetchall()
            col_str = ", ".join(f"{c[1]} {c[2]}" for c in cols)
            lines.append(f"  {tname}: {col_str}")
        conn.close()
        return "\n".join(lines)
    except Exception as exc:
        return f"Could not read schema: {exc}"


# Rich UI helpers


def _render_phase(
    label: str,
    content: str,
    border_style: str = "blue",
) -> None:
    """Render a phase step in a styled Panel."""
    if not content.strip():
        return

    stripped = content.strip()

    # Auto-detect SQL: content wrapped in ``` or starts with SQL keywords
    if _is_sql_content(stripped):
        renderable = Syntax(
            _strip_code_fences(stripped),
            "sql",
            theme="monokai",
            word_wrap=True,
        )
    else:
        renderable = stripped

    panel = Panel(
        renderable,
        title=f"[bold]{label}[/]",
        border_style=border_style,
        padding=(1, 2),
    )
    console.print(panel)


def _is_sql_content(text: str) -> bool:
    """Heuristic: does *text* look like SQL?"""
    if text.startswith("```"):
        return True
    _first = text.split("\n")[0].strip().upper()
    _keywords = {
        "SELECT", "INSERT", "UPDATE", "DELETE", "CREATE", "ALTER",
        "DROP", "WITH", "EXPLAIN", "DESCRIBE", "SHOW",
    }
    for kw in _keywords:
        if _first.startswith(kw) or _first.startswith(f"({kw}"):
            return True
    for line in text.split("\n"):
        upper = line.strip().upper()
        if any(kw in upper for kw in ("SELECT", "FROM", "WHERE",
                                       "GROUP BY", "ORDER BY", "JOIN")):
            return True
    return False


def _strip_code_fences(text: str) -> str:
    """Remove surrounding ```sql / ``` markers."""
    lines = text.split("\n")
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _render_results_table(exec_result: Any) -> None:
    """Render query execution results as a rich Table."""
    if not exec_result.columns:
        return

    nrows = len(exec_result.rows)
    table = Table(
        title=f"[bold]Query Results[/] "
        f"({nrows} row{'s' if nrows != 1 else ''})",
        title_justify="left",
        header_style="bold cyan",
        border_style="cyan",
        show_lines=False,
        pad_edge=True,
    )
    for col in exec_result.columns:
        table.add_column(str(col), overflow="fold")

    for i, row in enumerate(exec_result.rows[:30]):
        row_style = "dim" if i % 2 == 1 else ""
        table.add_row(*(str(v) for v in row), style=row_style)

    if nrows > 30:
        table.caption = (
            f"[dim]… truncated — {nrows} rows total[/]"
        )

    console.print(table)


def _render_summary(
    status: str,
    model_calls: int,
    input_tokens: int,
    output_tokens: int,
    elapsed: float,
    error_message: str | None = None,
) -> None:
    """Render the result summary in a compact stats Panel."""
    _status_style = {
        "executed": ("green", "✓"),
        "success": ("green", "✓"),
        "parse_error": ("red", "✗"),
        "compile_error": ("red", "✗"),
        "system_error": ("red", "✗"),
        "timeout": ("yellow", "⚠"),
        "unsafe_sql": ("yellow", "⚠"),
    }

    color, icon = _status_style.get(status, ("white", "?"))
    status_text = Text(f"{icon} {status}", style=f"bold {color}")

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold", width=16)
    grid.add_column()
    grid.add_row("Status:", status_text)
    grid.add_row("Model calls:", str(model_calls))
    grid.add_row("Input tokens:", f"{input_tokens:,}")
    grid.add_row("Output tokens:", f"{output_tokens:,}")
    grid.add_row("Wall time:", f"{elapsed:.1f} s")

    if error_message:
        grid.add_row("Error:", Text(error_message, style="red"))

    panel = Panel(
        grid,
        title="[bold]Result Summary[/]",
        border_style=color,
        padding=(1, 2),
    )
    console.print(panel)


# ── Result interpretation ───────────────────────────────────────────


def _interpret_results(
    llm: Any,
    question: str,
    sql: str,
    columns: tuple[str, ...],
    rows: tuple[tuple, ...],
) -> str | None:
    """Ask the LLM to interpret query results as a natural-language answer.

    Skips for ScriptedLLM (fixed scripted responses would be consumed).
    Returns ``None`` when interpretation is unavailable or fails.
    """
    if isinstance(llm, ScriptedLLM):
        return None

    nrows = len(rows)
    # Keep the prompt manageable — show at most 20 rows
    shown_rows = rows[:20]
    cols_str = " | ".join(str(c) for c in columns)
    rows_str = "\n".join(
        " | ".join(str(v) for v in row) for row in shown_rows
    )
    if nrows > 20:
        rows_str += f"\n… ({nrows} rows total)"

    prompt = (
        "You are a helpful data assistant. Given a user's question, the SQL "
        "query that was executed, and the results returned from the database, "
        "provide a concise natural-language answer.\n\n"
        f"# User's Question\n{question}\n\n"
        f"# SQL Executed\n{sql}\n\n"
        f"# Query Results ({nrows} rows)\n{cols_str}\n{rows_str}\n\n"
        "Answer the user's question based on these results. "
        "Be concise but complete."
    )

    messages = [Message(role="user", content=prompt)]
    params = GenerationParams(temperature=0.0, max_new_tokens=256)
    try:
        with console.status(
            "[bold green]💬 Interpreting results…[/]", spinner="dots"
        ):
            gen = llm.generate(messages, params)
        return gen.text.strip()
    except Exception:
        return None


def _interpret_error(
    llm: Any,
    question: str,
    status: str,
    error_message: str | None,
) -> str | None:
    """Ask the LLM to explain an error or unusual status to the user."""
    if isinstance(llm, ScriptedLLM):
        return None
    if not error_message:
        return None

    prompt = (
        "You are a helpful data assistant. A user asked a question but the "
        "database agent encountered an error. Explain what happened in plain "
        "language — no technical jargon.\n\n"
        f"# User's Question\n{question}\n\n"
        f"# Status\n{status}\n\n"
        f"# Technical Error\n{error_message}\n\n"
        "Explain the error to the user and suggest next steps if applicable."
    )

    messages = [Message(role="user", content=prompt)]
    params = GenerationParams(temperature=0.0, max_new_tokens=128)
    try:
        with console.status(
            "[bold yellow]💬 Explaining error…[/]", spinner="dots"
        ):
            gen = llm.generate(messages, params)
        return gen.text.strip()
    except Exception:
        return None


# Pipeline


def _run_pipeline(
    system: TwoAgentSystem,
    question: str,
    db_path: str,
    debug: bool = False,
    interpret: bool = True,
) -> None:
    console.print(Rule(style="dim"))

    # Question header panel
    header = Panel(
        f"[bold]{question}[/]\n[dim]{db_path}[/dim]",
        title="[bold]Question[/]",
        border_style="cyan",
        padding=(1, 2),
    )
    console.print(header)

    qi = QuestionInput(
        question_id="interactive",
        benchmark="interactive",
        db_id="test_db",
        db_path=db_path,
        question=question,
    )
    started = time.monotonic()
    try:
        with console.status(
            "[bold yellow]⏳ Agent is thinking…[/]", spinner="dots"
        ):
            result = system.predict(
                qi, Budget(max_retries=10, max_model_calls=120)
            )
    except Exception as exc:
        console.print(
            Panel(
                f"[red]{type(exc).__name__}: {exc}[/]",
                title="[bold red]System Error[/]",
                border_style="red",
                padding=(1, 2),
            )
        )
        import traceback

        traceback.print_exc()
        return
    elapsed = time.monotonic() - started

    # Render each attempt
    for attempt in result.intermediate_artifacts.get("attempts", []):
        phase = attempt.get("phase", "?")
        raw = attempt.get("raw_output", "")

        if phase == "primary":
            _render_phase(
                "🧠 Phase 1: Primary Agent", raw, border_style="blue",
            )
        elif phase == "primary_repair":
            _render_phase(
                "🔧 Phase 1: Primary Repair", raw, border_style="yellow",
            )
        elif phase == "view":
            _render_phase(
                "🔍 Phase 2: View Agent", raw, border_style="magenta",
            )

        if debug and attempt.get("prompt"):
            _render_phase(
                f"Prompt ({phase})", attempt["prompt"], border_style="dim",
            )

        problem = attempt.get("problem")
        if problem:
            console.print(
                Panel(
                    f"[bold yellow]⚠ {problem}[/]",
                    title=f"[bold yellow]Agent Error ({phase})[/]",
                    border_style="yellow",
                    padding=(1, 2),
                )
            )

    # Final SQL
    if result.generated_sql:
        _render_phase(
            "✅ Final SQL", result.generated_sql, border_style="green",
        )

    # Views
    for v in result.intermediate_artifacts.get("views", []):
        _render_phase(
            f"📐 View: {v['name']}", v["sql"], border_style="magenta",
        )

    # Summary
    _render_summary(
        status=result.status,
        model_calls=result.model_calls,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        elapsed=elapsed,
        error_message=result.error_message,
    )

    # Query execution results
    if result.status == "executed" and result.generated_sql:
        views = [
            ViewDefinition(name=v["name"], sql=v["sql"])
            for v in result.intermediate_artifacts.get("views", [])
        ]
        exec_result = run_query(db_path, result.generated_sql, views)
        if exec_result.columns:
            _render_results_table(exec_result)
        if interpret:
            response = _interpret_results(
                system.llm,
                question,
                result.generated_sql,
                exec_result.columns,
                exec_result.rows,
            )
            if response:
                console.print(
                    Panel(
                        response,
                        title="[bold]💬 Response[/]",
                        border_style="green",
                        padding=(1, 2),
                    )
                )

    # Interpret errors/status when not executed
    if (
        interpret
        and result.status != "executed"
        and result.status != "success"
    ):
        response = _interpret_error(
            system.llm,
            question,
            result.status,
            result.error_message,
        )
        if response:
            console.print(
                Panel(
                    response,
                    title="[bold]💬 What happened?[/]",
                    border_style="yellow",
                    padding=(1, 2),
                )
            )


def _run_demo(
    system: TwoAgentSystem,
    db_path: str,
    debug: bool = False,
    interpret: bool = True,
) -> None:
    console.print(
        Panel(
            "[bold]Two-Phase Text2SQL Agent[/] | [cyan]Demo Mode[/]",
            border_style="cyan",
            padding=(1, 2),
        )
    )
    for q in [
        "How many active employees are in each department?",
        "List all departments.",
    ]:
        _run_pipeline(system, q, db_path, debug=debug, interpret=interpret)


def _interactive_loop(
    system: TwoAgentSystem,
    db_path: str,
    debug: bool = False,
    interpret: bool = True,
) -> None:
    mm = system.llm.model if hasattr(system.llm, "model") else "offline"
    budget = system.config.schema_token_budget

    console.print()
    console.print(
        Panel(
            "[bold]Two-Phase Text2SQL Agent[/]\n"
            f"[dim]Model:[/] {mm}  |  "
            f"[dim]Schema budget:[/] {budget:,} tokens\n"
            f"[dim]DB:[/]    {db_path}",
            border_style="cyan",
            padding=(1, 2),
        )
    )

    # Help reference
    _render_help()

    cur_db = db_path
    while True:
        try:
            label = Path(cur_db).name
            line = Prompt.ask(
                f"[bold cyan]db={label}>[/]"
            ).strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line in ("/help", "help"):
            _render_help()
            continue
        if line == "/schema":
            schema_text = _format_schema(cur_db)
            console.print(
                Panel(
                    schema_text,
                    title="[bold]Schema[/]",
                    border_style="cyan",
                    padding=(1, 2),
                )
            )
            continue
        if line.startswith("/db "):
            p = line[4:].strip()
            if not Path(p).is_file():
                console.print(f"[red]File not found:[/] {p}")
            else:
                cur_db = str(Path(p).resolve())
                schema_text = _format_schema(cur_db)
                console.print(f"[green]Switched to:[/] {cur_db}")
                console.print(
                    Panel(
                        schema_text,
                        title="[bold]Schema[/]",
                        border_style="cyan",
                        padding=(1, 2),
                    )
                )
            continue
        if line.startswith("/"):
            console.print(f"[yellow]Unknown command:[/] {line}")
            continue
        _run_pipeline(system, line, cur_db, debug=debug, interpret=interpret)


def _render_help() -> None:
    """Show available commands in a clean Table."""
    table = Table(
        title="[bold]Commands[/]",
        title_justify="left",
        box=None,
        pad_edge=False,
        show_header=False,
    )
    table.add_column("cmd", style="bold cyan", width=20)
    table.add_column("desc", style="dim")
    table.add_row("/quit", "Exit the interactive session")
    table.add_row(
        "/db <path>", "Switch to a different SQLite database"
    )
    table.add_row("/schema", "Show the current database schema")
    table.add_row("/help", "Show this help message")
    console.print(table)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Interactive two-phase Text2SQL agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="ScriptedLLM, no GPU",
    )
    p.add_argument(
        "--llm-base-url",
        default="http://127.0.0.1:8080/v1",
    )
    p.add_argument(
        "--llm-model",
        default="qwen2.5-coder-7b-instruct",
    )
    p.add_argument("--db-path", default=None)
    p.add_argument(
        "--no-interpret",
        action="store_true",
        help="Skip interpreting SQL results as natural language",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Show full prompts sent to the LLM",
    )
    args = p.parse_args()

    if args.offline:
        system = _build_offline_system()
    else:
        system = _build_live_system(args.llm_base_url, args.llm_model)

    db_path = _ensure_test_db(args.db_path)

    # Install rich traceback handler for beautiful error display
    from rich.traceback import install as install_rich_tb

    install_rich_tb(show_locals=False)

    interpret = not args.no_interpret

    if args.offline:
        _run_demo(
            system,
            db_path,
            debug=args.debug,
            interpret=interpret,
        )
    else:
        _interactive_loop(
            system,
            db_path,
            debug=args.debug,
            interpret=interpret,
        )


if __name__ == "__main__":
    main()
