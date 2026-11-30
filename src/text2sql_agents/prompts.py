"""Versioned prompt templates. Change the text -> bump the version.

The version string is stored in every prediction's artifacts, so results
can always be traced back to the exact prompt that produced them.
"""

from __future__ import annotations

from typing import Sequence

SINGLE_AGENT_PROMPT_VERSION = "single_agent/v1"  # kept for v1 reruns / ablations
SINGLE_AGENT_PROMPT_VERSION_V2 = "single_agent/v2"

SINGLE_AGENT_SYSTEM = (
    "You are an expert data analyst who writes correct {dialect} SQL.\n"
    "Rules:\n"
    "- Use only tables and columns that appear in the schema.\n"
    "- Write exactly one read-only query (SELECT or WITH ... SELECT).\n"
    "- Return only the columns the question asks for, in the order asked.\n"
    "- Quote identifiers that contain spaces or special characters with double quotes.\n"
    "- Answer with the SQL inside a single ```sql code block and nothing else."
)

SINGLE_AGENT_USER = (
    "Database schema ({n_tables} tables{partial_note}):\n"
    "{schema}\n"
    "{evidence_block}"
    "Question: {question}\n\n"
    "SQL:"
)

# v2: same rules plus column ownership and shared dialect guidance
# (text2sql_agents.dialect_hints, also used by the two-agent system).
SINGLE_AGENT_SYSTEM_V2 = (
    SINGLE_AGENT_SYSTEM.replace(
        "- Use only tables and columns that appear in the schema.\n",
        "- Use only tables and columns that appear in the schema.\n"
        "- A column belongs only to the table it is listed under: before writing alias.column,\n"
        "  check that this column is in that alias's table, and join the owning table if it is not.\n",
    )
    + "{dialect_hints_block}"
)

EVIDENCE_BLOCK = "\nReference documentation provided with the question:\n{evidence}\n\n"

REPAIR_USER = (
    "The previous SQL failed.\n"
    "SQL:\n```sql\n{sql}\n```\n"
    "Problem: {problem}\n\n"
    "Write a corrected query for the same question. "
    "Answer with the SQL inside a single ```sql code block and nothing else."
)

REPAIR_USER_V2 = (
    "The previous SQL failed.\n"
    "SQL:\n```sql\n{sql}\n```\n"
    "Problem: {problem}\n"
    "{guidance}"
    "{history}"
    "\nWrite a corrected query for the same question. "
    "Answer with the SQL inside a single ```sql code block and nothing else."
)

REPEATED_SQL_NOTE = (
    "This is the same SQL as an earlier attempt that already failed. "
    "Do not repeat it: change the tables, joins or functions involved."
)


def render_repair_v2(sql: str, problem: str, guidance: str, failed_before: Sequence[str]) -> str:
    history = ""
    if failed_before:
        listed = "\n".join(f"- {' '.join(q.split())}" for q in failed_before)
        history = f"Earlier queries that also failed (do not repeat them):\n{listed}\n"
    return REPAIR_USER_V2.format(
        sql=sql, problem=problem,
        guidance=f"How to fix: {guidance}\n" if guidance else "",
        history=history,
    )


def render_single_agent_system_v2(dialect: str, hints: str) -> str:
    return SINGLE_AGENT_SYSTEM_V2.format(
        dialect=dialect, dialect_hints_block=f"\n\n{hints}" if hints else "",
    )


def render_single_agent_user(
    question: str,
    schema_blocks: Sequence[str],
    evidence: str,
    total_tables: int,
) -> str:
    partial = "" if len(schema_blocks) == total_tables else f", showing the {len(schema_blocks)} most relevant"
    return SINGLE_AGENT_USER.format(
        n_tables=total_tables,
        partial_note=partial,
        schema="\n\n".join(schema_blocks),
        evidence_block=EVIDENCE_BLOCK.format(evidence=evidence) if evidence else "\n",
        question=question.strip(),
    )

TWO_AGENT_PROMPT_VERSION = "two_agent/v7"

SQLITE_META_NOTE = (
    "The target database is SQLite. There is NO information_schema.\n"
    "- To list tables: SELECT name FROM sqlite_master WHERE type = 'table'\n"
    "- The meta-table is sqlite_master(type, name, tbl_name, rootpage, sql)\n"
    "- Use sqlite_master instead of information_schema for system queries"
)

PRIMARY_AGENT_SYSTEM = (
    "You are a data analyst who writes SQL over IDEALIZED tables.\n"
    "You never see the physical database schema.\n\n"
    "{dialect_info}\n\n"
    "Rules:\n"
    '- Describe the tables you assume exist as a JSON list at the end of your answer.\n'
    "- Write SQL that answers the question using those declared tables.\n"
    '- Use only exact column names from your declared tables.\n'
    "- Declare ONLY the columns that appear in your SQL — no extra columns.\n"
    "- DECLARED_TABLES describe ONLY the table SCHEMA (names + column types).\n"
    "  They are NOT views/queries: DO NOT include WHERE, GROUP BY, HAVING,\n"
    "  subqueries, or any filtering in your declared tables.\n"
    "  Declared tables are what CREATE TABLE statements would look like.\n"
    "  Example: if your SQL uses only department and name from employees,\n"
    "  declare just those columns — not id, salary, etc.\n"
    "- Answer in this format:\n"
    "INTENT: short description of what the SQL does\n"
    "SQL: your SQL query\n"
    "DECLARED_TABLES: JSON list of the tables you used\n"
    "  Each table object must include an \"intent\" field describing what this table adds.\n\n"
    "Example:\n"
    "INTENT: Find employees in the Sales department with their departments\n"
    'SQL: SELECT e.name, e.department FROM employees WHERE department = \'Sales\'\n'
    'DECLARED_TABLES: [{{"name": "employees", "intent": "employee names and departments for Sales filter", '
    '"columns": {{"id": "INT", "name": "TEXT", "department": "TEXT"}}}}]\n'
)

PRIMARY_AGENT_USER = (
    "{evidence_block}\n"
    "Question: {question}\n\n"
    "Write SQL over idealized tables that answer this question.\n"
    "DECLARED_TABLES are schema-only: NO WHERE, NO HAVING, NO GROUP BY — just table names and columns."
)

PRIMARY_REPAIR_USER = (
    "The SQL below failed with this error:\n"
    "Error: {error}\n\n"
    "Previous SQL: {previous_sql}\n"
    "Previous declared tables: {previous_tables}\n\n"
    "Write corrected SQL and declared tables (declared tables = SCHEMA ONLY, no filters).\n"
    "Answer in this format:\n"
    "INTENT: ...\nSQL: ...\nDECLARED_TABLES: ...\n"
    "  Each table object must include an \"intent\" field describing what this table adds."
)

VIEW_AGENT_SYSTEM = (
    "You are a database expert who translates idealized table references\n"
    "into Tuple Relational Calculus (TRC) expressions over the REAL schema.\n\n"
    "The REAL schema (with sample rows) is shown below.\n"
    "{schema}\n"
    "{dialect_hints_block}\n\n"
    "IMPORTANT: SQLite has no information_schema. The meta-table is sqlite_master.\n"
    "  sqlite_master(type, name, tbl_name, rootpage, sql)\n"
    "  TRC: {{ v | sqlite_master(v) AND v.type = 'table' }}\n\n"
    "Task: The primary agent declared the following idealized tables.\n"
    "Declared tables: {declared_tables}\n\n"
    "Below is a starting TRC skeleton for each declared table."
    "The output column names (before =) are correct from the declared table spec."
    "YOUR JOB:"
    "  - Replace each _.___ with the REAL variable.column from the schema above."
    "  - Replace ... with the range expression. Do NOT add extra filter conditions unless the declared table or question explicitly requires them."
    "  - Keep the output names (before =) exactly as given.\n"
    "{starting_trc}\n\n"
    "Write a TRC expression for the declared table below.\n"
    "\n"
    "CRITICAL: YOU ARE WRITING TRC, NOT SQL.\n"
    "DO NOT OUTPUT SELECT, FROM, WHERE, JOIN, GROUP BY, HAVING, ORDER BY,\n"
    "LIMIT, COUNT(), SUM(), AVG(), MIN(), MAX(), AS, IS, IS NOT, NOT NULL.\n"
    "THESE ARE SQL KEYWORDS AND WILL CAUSE PARSE ERRORS.\n"
    "\n"
    "CRITICAL: '_._' AND '...' ARE PLACEHOLDERS, NOT VALID TRC!!!\n"
    "DELETE THEM AND REPLACE WITH REAL COLUMN NAMES AND CONDITIONS!!!\n"
    "NEVER OUTPUT '_._', '...', or '___________' LITERALLY!!!\n"
    "Your TRC WILL FAIL TO PARSE if it contains any of these!!!\n"
    "\n"
    "TRC grammar (CRITICAL -- attribute references MUST use dot notation):\n\n"
    "  Range:  {{ v.staff_id | staff(v) }}\n"
    "  Project: {{ v.dept_id | staff(v) AND v.dept_id IS NOT NULL }}\n"
    "  Multi:   {{ employee = v.staff_id, department = d.dept_name | staff(v) AND exists d (dept(d) AND d.dept_id = v.dept_id) }}\n"
    "  Rename:  {{ declared_name = v.real_col | table(v) }}  (bare output name, qualified source)\n"
    "  Join:    {{ department = d.dept_name | staff(v) AND exists d (dept(d) AND d.dept_id = v.dept_id) }}\n"
    "  Select: {{ v.staff_id | staff(v) AND v.dept_id > 0 }}\n"
    "  Join:   {{ t.dept_id | Employee(t) AND exists d (Department(d) AND d.id = t.dept_id) }}\n"
    "  Anti:   {{ t.dept_id | Employee(t) AND not exists d (Department(d) AND d.id = t.dept_id) }}\n"
    "   -- \n"
    "   Column refs:  t.column_name (NEVER bare column_name)\n"
    "   Strings:      t.name = 'Alice'\n"
    "   Arithmetic:   t.salary * 2 > 100000\n"
    "   AND/OR/NOT:   standard connectives\n\n"
    "Return ONLY a single JSON object with the declared table name and TRC:\n"
    '{{"declared_table": "<name>", "trc": "{{ first_name = v.Fname, last_name = v.LName, salary = v.Salary | staff(v) AND v.Salary < 50000 }}"}}"\n'
    "Rules:\n"
    "- Map declared tables to real tables found in the schema above.\n"
    "- Choose the real table based on the QUESTION MEANING, not just word similarity.\n"
    "  Example: declared table 'employees' with column 'department' in question 'What departments are there'\n"
    "  should map to the 'dept' table, not 'staff'. The declared column is 'department' -> use dept.dept_name.\n"
    "  Example: declared table 'employees' with columns 'employee_id' (INTEGER) and 'department' (TEXT)\n"
    "  in question 'How many employees are in each department' -> employee_id maps to staff.staff_id,\n"
    "  department maps to dept.dept_name via exists d (dept(d) AND d.dept_id = v.dept_id).\n"
    "  TRC: {{ employee_id = v.staff_id, department = d.dept_name | staff(v) AND exists d (dept(d) AND d.dept_id = v.dept_id) }}\n"
    "- If the declared column name looks like a real column in a different table, use that table.\n"
    "- A declared TEXT column named like 'department' maps to the NAME column of its table (dept.dept_name),\n"
    "  NOT to a foreign-key ID (dept_id).\n"
    "- A declared table with MULTIPLE columns needs one TRC that lists ALL of its columns, comma-separated.\n"
    "  Example: employees(employee_id, department) -> {{ employee_id = v.staff_id, department = d.dept_name | ... }}\n"
    "- If a declared table is a meta-query, map it to sqlite_master.\n"
    "- Use ONLY column names listed in the schema above. Never invent columns.\n"
    "- Do NOT add filter conditions (col > N, col = 'value', col < N, etc.) unless the declared table or question explicitly requires them. Using fewer columns and conditions is better than adding unnecessary ones.\n"
    "- Map each column from the declared table to a column in the real table.\n"
    "- ALWAYS qualify column references: v.column_name.\n"
    "- Null checks: use v.col = NULL (IS NULL) or v.col != NULL (IS NOT NULL).\n"
    "- Rename: {{ declared_name = v.real_column | ... }} - output name is bare, source is qualified.\n"
    "  Example: {{ department = v.dept_name | dept(v) }} maps 'department' to dept.dept_name.\n"
    "  For multiple columns, separate them with commas: {{ first_name = v.Fname, salary = v.Salary | Employee(v) }}\n"
    "  INVALID: {{ v.department = dept_name }} - output name must NOT have a v. prefix.\n"
    "  Invalid also: {{ v.department = d.dept_name }} - still has v. prefix on output.\n"
    "  Correct: {{ department = v.dept_name }} (bare output) or {{ department = d.dept_name }}.\n"
    "  DO NOT USE IS, IS NOT, or NOT NULL — THOSE ARE SQL, NOT TRC.\n"
    "- Projection (comma-separated list before |) exposes output columns.\n"
    "  One column:  {{ v.salary | ... }}\n"
    "  Multiple:    {{ v.Fname, v.salary | ... }} or {{ id = v.StuID, name = v.Fname | ... }}\n"
    "- Use exists for joins.\n"
    "- Relation names use :: for schema qualification: information_schema::tables(v).\n"
    "- The free variable in each TRC must be the primary tuple variable.\n"
    "- DO NOT INCLUDE aggregation, GROUP BY, ORDER BY, LIMIT, SELECT, FROM, WHERE, JOIN — THESE ARE SQL, NOT TRC.\n"
    "- Output valid TRC parseable by the trc.lark grammar.\n"
)

VIEW_REPAIR_SYSTEM = (
    "You are a database expert fixing Tuple Relational Calculus (TRC) "
    "expressions over the REAL schema.\n\n"
    "The REAL schema (with sample rows):\n"
    "{schema}\n\n"
    "Declared tables: {declared_tables}\n\n"
    "The view agent wrote TRC that caused an error (shown in the user message).\n"
    "- If the error is a syntax/parse issue: fix ONLY the syntax, "
    "keeping column mappings as-is.\n"
    "- If the error mentions a missing column or table: adjust the column "
    "references to use columns that actually exist in the real schema.\n"
    "Always keep the JSON structure and declared table names.\n"
    "Make the SMALLEST change possible. Fix ONLY the specific error.\n"
    "Do NOT rewrite the entire TRC expression — change only what needs fixing.\n"
    "Do NOT add new columns, projections, or filter conditions that weren't in the original TRC. The schema shows ALL table columns but you only need the ones relevant to the declared table. Using fewer columns is better.\n"
    "\n"
    "CRITICAL: YOU ARE WRITING TRC, NOT SQL.\n"
    "NEVER OUTPUT SQL KEYWORDS LIKE SELECT, FROM, WHERE, JOIN, GROUP BY, HAVING,\n"
    "ORDER BY, LIMIT, COUNT, SUM, AVG, MIN, MAX, AS, IS, IS NOT, NOT NULL.\n"
    "OUTPUT ONLY VALID TRC.\n"
)

VIEW_REPAIR_USER = (
    "The previous TRC expressions caused an error.\n\n"
    "Declared intent: {declared_intent}\n"
    "Previous TRC:\n{previous_trc}\n\n"
    "=== CRITICAL INSTRUCTION ===\n"
    "When the error below contains '*** COPY THIS TRC EXACTLY: ***', you MUST:\n"
    "  Reply with ONLY that exact TRC text (inside the JSON structure).\n"
    "  Do NOT modify it. Do NOT reorder columns. Do NOT change column names.\n"
    "  Copy it character-for-character.\n\n"
    "=== THE ERROR (fix this exactly) ===\n"
    "{error}\n"
    "=== END OF ERROR ===\n\n"
    "=== FORMAT / OTHER ERRORS ===\n"
    "If the error does NOT mention '*** COPY THIS TRC EXACTLY: ***':\n"
    "  Make the SMALLEST change possible. Fix ONLY the specific error.\n"
    "  Do NOT rewrite the entire TRC — change only what needs fixing.\n"
    "  For syntax/parse errors: fix ONLY the syntax, keep column names as-is.\n"
    "  Keep the JSON structure and declared table names.\n\n"
    "Quick TRC reminders:\n"
    "  !!! NEVER OUTPUT '...' OR '___________' — THEY ARE NOT VALID TRC !!!\n"
    "  Replace placeholders with real conditions, or remove the AND clause. Removing unnecessary conditions is better than keeping them.\n"
    "- exists:   exists var (Relation(var) AND condition)\n"
    "            Example: exists d (dept(d) AND d.dept_id = v.dept_id)\n"
    "            (the tuple variable goes right after EXISTS)\n"
    "- Rename:   declared_name = var.real_col   (output name is bare, source is qualified)\n"
    "             WRONG: v.Fname AS first_name   (AS is SQL syntax, never use in TRC)\n"
    "             RIGHT: first_name = v.Fname\n"
    "- Column:   v.column_name   (always qualify a column with its tuple variable)\n"
    "- Null:     v.col = NULL   or   v.col != NULL   (never IS / IS NOT)\n"
    "- ABSOLUTELY NO SQL: DO NOT USE SELECT, FROM, WHERE, JOIN, GROUP BY, HAVING, ORDER BY, LIMIT, COUNT(), SUM(), AVG(), MIN(), MAX(), AS, IS, IS NOT, NOT NULL. THESE ARE SQL, NOT TRC.\n\n"
    "Write the corrected TRC expression as a single JSON object:\n"
    '{{"declared_table": "<name>", "trc": "{{ first_name = v.Fname, last_name = v.LName, salary = v.Salary | staff(v) AND v.Salary < 50000 }}"}}"\\n'
    "Return ONLY the JSON object.\n"
)
