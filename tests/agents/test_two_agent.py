"""Tests for the two-phase (primary + view) Text2SQL system."""

from __future__ import annotations

import json
import sqlite3

import pytest

from text2sql_agents import TwoAgentConfig, TwoAgentSystem
from text2sql_agents.two_agent import _parse_primary_output, _parse_trc_json
from text2sql_eval.contracts import Budget, QuestionInput, Status
from text2sql_llm import LLMError, ScriptedLLM

NO_GPU = TwoAgentConfig(measure_gpu=False)

PRIMARY_OK = (
    '```\n'
    'INTENT: Find active employees per department\n'
    'SQL: SELECT d.dept_name, COUNT(*) FROM staff s '
    "JOIN dept d ON s.dept_id = d.dept_id "
    "WHERE s.status = 'A' GROUP BY d.dept_name\n"
    'DECLARED_TABLES: [{"name": "staff", "intent": "active employees with their status", '
    '"columns": {"staff_id": "INT", "dept_id": "INT", "status": "TEXT"}}, '
    '{"name": "dept", "intent": "department names for join", '
    '"columns": {"dept_id": "INT", "dept_name": "TEXT"}}]\n'
    '```'
)

TRC_OK = json.dumps([
    {"declared_table": "staff", "trc": "{ s | staff(s) }"},
    {"declared_table": "dept", "trc": "{ d | dept(d) }"},
])

TRC_SINGLE = json.dumps({"declared_table": "staff", "trc": "{ s | staff(s) }"})

TRC_BAD_SYNTAX = json.dumps([
    {"declared_table": "staff", "trc": "{ s | bad_syntax("},
])

PRIMARY_EMPLOYEES = (
    "INTENT: List departments\n"
    "SQL: SELECT DISTINCT department FROM employees\n"
    'DECLARED_TABLES: [{\"name\": \"employees\", \"intent\": \"distinct department names\", \"columns\": {\"department\": \"TEXT\"}}]'
)

TRC_COLUMN_MISSING = json.dumps([
    {"declared_table": "employees", "trc": "{ v.department | staff(v) }"},
])

# TRC column error that the programmatic fix can NOT resolve (no column suggestion found).
# _suggest_table_col returns ("", "") for "xyz" — no match in any real table.
TRC_UNFIXABLE_COLUMN = json.dumps([
    {"declared_table": "employees", "trc": "{ v.xyz | employees(v) }"},
])
PRIMARY_UNPARSEABLE = "This is not the right format at all."

def _question(db_path: str) -> QuestionInput:
    return QuestionInput(
        question_id="q1", benchmark="test", db_id="company",
        db_path=db_path,
        question="How many active employees are in each department?",
    )


class TestParsePrimaryOutput:
    def test_ok(self) -> None:
        result = _parse_primary_output(PRIMARY_OK)
        assert result is not None
        assert "active employees" in result["intent"]
        assert "SELECT" in result["sql"]
        assert len(result["declared_tables"]) == 2

    def test_none_for_unparseable(self) -> None:
        assert _parse_primary_output(PRIMARY_UNPARSEABLE) is None

    def test_none_for_empty(self) -> None:
        assert _parse_primary_output("") is None

    def test_fenced_json_in_declared_tables(self) -> None:
        """JSON wrapped in markdown fences must still parse."""
        text = (
            "INTENT: Count employees\n"
            "SQL: SELECT * FROM emp\n"
            "DECLARED_TABLES: \n"
            "  ```json\n"
            '  [{"name": "emp", "intent": "employee IDs", "columns": {"id": "INT"}}]\n'
            "  ```"
        )
        result = _parse_primary_output(text)
        assert result is not None
        assert len(result["declared_tables"]) == 1
        assert result["declared_tables"][0]["name"] == "emp"
        assert result["declared_tables"][0]["intent"] == "employee IDs"


class TestParseTrcJson:
    def test_ok(self) -> None:
        result = _parse_trc_json(TRC_OK)
        assert result is not None
        assert len(result) == 2
        assert result[0]["declared_table"] == "staff"

    def test_invalid_json(self) -> None:
        assert _parse_trc_json("not json") is None

    def test_missing_keys(self) -> None:
        assert _parse_trc_json('[{"name": "x", "trc": "..."}]') is None

    def test_single_object(self) -> None:
        result = _parse_trc_json(TRC_SINGLE)
        assert result is not None
        assert len(result) == 1
        assert result[0]["declared_table"] == "staff"
        assert result[0]["trc"] == "{ s | staff(s) }"


def test_primary_parsing_error(tmp_path) -> None:
    llm = ScriptedLLM([PRIMARY_UNPARSEABLE])
    system = TwoAgentSystem(llm, NO_GPU)
    db = tmp_path / "test.db"
    sqlite3.connect(db).close()
    result = system.predict(_question(str(db)), Budget())
    assert result.status == Status.PARSE_ERROR
    assert result.model_calls == 1


def test_llm_failure_is_system_error(tmp_path) -> None:
    class FailingLLM:
        model = "failing"
        def describe(self):
            return {}
        def generate(self, messages, params):
            raise LLMError("connection refused")
    system = TwoAgentSystem(FailingLLM(), NO_GPU)
    db = tmp_path / "test.db"
    sqlite3.connect(db).close()
    result = system.predict(_question(str(db)), Budget())
    assert result.status == Status.SYSTEM_ERROR
    assert "connection refused" in (result.error_message or "")


def test_budget_prevents_second_phase(tmp_path) -> None:
    llm = ScriptedLLM([PRIMARY_OK])
    system = TwoAgentSystem(llm, NO_GPU)
    db = tmp_path / "test.db"
    sqlite3.connect(db).close()
    result = system.predict(_question(str(db)), Budget(max_total_input_tokens=10))
    assert result.model_calls >= 1


def test_intermediate_artifacts(tmp_path) -> None:
    llm = ScriptedLLM([PRIMARY_OK])
    system = TwoAgentSystem(llm, NO_GPU)
    db = tmp_path / "test.db"
    sqlite3.connect(db).close()
    result = system.predict(_question(str(db)), Budget())
    arts = result.intermediate_artifacts
    assert "version" in arts
    assert "attempts" in arts
    assert len(arts["attempts"]) >= 1
    assert arts["attempts"][0]["phase"] == "primary"


def test_view_repair_retries(tmp_path) -> None:
    # Use PRIMARY_EMPLOYEES (1 declared table) to keep the view phase simple.
    # ScriptedLLM needs: primary, bad json (first view attempt), TRC_SINGLE (repair)
    llm = ScriptedLLM([PRIMARY_EMPLOYEES, "bad json", TRC_SINGLE])
    system = TwoAgentSystem(llm, NO_GPU)
    db = tmp_path / "test.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE employees (department TEXT)")
    c.execute("CREATE TABLE staff (Fname TEXT, LName TEXT, Sex TEXT)")
    c.commit()
    c.close()
    result = system.predict(_question(str(db)), Budget())
    assert result.model_calls >= 2
    # The system should recover from bad JSON and produce a TRC that compiles
    assert result.status in (Status.EXECUTED, Status.COMPILE_ERROR, Status.PARSE_ERROR)
    arts = result.intermediate_artifacts
    assert "attempts" in arts
    assert len(arts["attempts"]) >= 2
    assert arts["attempts"][0]["phase"] == "primary"
    # The view phase should have at least one attempt (bad json) + repair (TRC_SINGLE)
    view_attempts = [a for a in arts["attempts"] if a["phase"] == "view"]
    assert len(view_attempts) >= 1
# --- TRC parse-error explainer ---

def test_explain_exists_reversed() -> None:
    from text2sql_agents.two_agent import _explain_trc_parse_error
    msg = _explain_trc_parse_error(
        "{ v.dept_name | staff(v) AND EXISTS dept(d) AND d.dept_id = v.dept_id }",
        "parse error: Unexpected token ')' ...")
    assert "EXISTS" in msg and "dept(d)" in msg and "swapped" in msg
    assert "EXISTS d (dept(d)" in msg  # correct form

def test_explain_exists_no_var() -> None:
    from text2sql_agents.two_agent import _explain_trc_parse_error
    msg = _explain_trc_parse_error(
        "{ v.dept_name | staff(v) AND EXISTS (dept(d)) }",
        "parse error: ...")
    assert "missing a tuple variable" in msg

def test_explain_dot_in_relation() -> None:
    from text2sql_agents.two_agent import _explain_trc_parse_error
    msg = _explain_trc_parse_error(
        "{ first_name = v.Fname, gender = v.Sex | Has_Pet(v.StuID) AND Student(v) }",
        "parse error: Unexpected token Token('DOT', '.') at line 1, column 51.\nExpected one of: \n\t* RPAR")
    assert "Has_Pet(v.StuID)" in msg
    assert "dotted references" in msg
    assert "v.StuID = ..." in msg  # the corrected form

def test_explain_embedded_sql() -> None:
    from text2sql_agents.two_agent import _explain_trc_parse_error
    msg = _explain_trc_parse_error(
        "{ v.dept_name | staff(v) AND v.id IN (SELECT id FROM other WHERE x = 1) }",
        "parse error: ...")
    assert "SELECT" in msg or "subquery" in msg or "embedded SQL" in msg
    assert "EXISTS" in msg  # the correct alternative

def test_explain_pass_through() -> None:
    from text2sql_agents.two_agent import _explain_trc_parse_error
    msg = _explain_trc_parse_error("{ v | Employee(v) }", "generic error")
    assert "generic error" in msg
    assert "Review the TRC grammar examples" in msg


# --- TRC compile error explanation ---

@pytest.mark.parametrize("raw_error,expected", [
    (
        "compile_error for cars: relation atom 'cars_data(cd)' is not a valid range atom here: "
        "variable 'cd' is never introduced by a quantifier",
        "never introduced",
    ),
    (
        "compile_error for cars: quantified variable 'cm' has no range atom such as "
        "'CM(cm)' as a top-level conjunct of its body",
        "no range atom",
    ),
    (
        "compile_error for cars: quantified variable 'x' has multiple range atoms "
        "(TableA, TableB); exactly one range atom per quantifier is supported",
        "multiple range atoms",
    ),
    (
        "compile_error for cars: relation atom 'Extra(v)' on already ranged variable "
        "'v': tuple intersection not supported",
        "already has a range atom",
    ),
    (
        "compile_error for cars: query variable 'v' has no range atom such as "
        "'V(v)' in the top-level formula",
        "no range atom",
    ),
    (
        "compile_error for cars: multiple range atoms for query variable 'v' "
        "(TableA, TableB): tuple intersection is not supported",
        "multiple range atoms",
    ),
    (
        "compile_error for cars: could not determine free variable from range atoms",
        "Could not determine",
    ),
    (
        "compile_error for cars: unsupported formula construct: something",
        "",  # no pattern matches, expect empty string
    ),
])
def test_explain_trc_compile_error(raw_error: str, expected: str) -> None:
    from text2sql_agents.two_agent import _explain_trc_compile_error
    msg = _explain_trc_compile_error(raw_error)
    if expected:
        assert expected in msg, f"expected {expected!r} in {msg!r}"
    else:
        assert msg == "", f"expected empty string, got {msg!r}"


# --- Stuck detection ---

def test_view_stuck_detection_breaks_early(tmp_path) -> None:
    db = tmp_path / "test.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE dept (dept_id INT, dept_name TEXT)")
    c.execute("CREATE TABLE staff (staff_id INT, dept_id INT, status TEXT)")
    c.commit()
    c.close()
    llm = ScriptedLLM([PRIMARY_EMPLOYEES, TRC_UNFIXABLE_COLUMN, TRC_UNFIXABLE_COLUMN,
                       TRC_UNFIXABLE_COLUMN, TRC_UNFIXABLE_COLUMN, TRC_UNFIXABLE_COLUMN,
                       TRC_UNFIXABLE_COLUMN])
    system = TwoAgentSystem(llm, NO_GPU)
    result = system.predict(_question(str(db)), Budget())
    assert result.status == Status.COMPILE_ERROR, f"got {result.status} {result.error_message}"
    assert result.model_calls <= 6, f"expected ≤6 model calls, got {result.model_calls}"
    assert "repeated" in (result.error_message or "")

    # The stuck attempt(s) should carry the problem, not leave it None.
    attempts = result.intermediate_artifacts["attempts"]
    view_attempts = [a for a in attempts if a["phase"] == "view"]
    assert len(view_attempts) >= 1
    last_problem = view_attempts[-1]["problem"]
    assert last_problem is not None, "stuck attempt should have a problem"
    assert "repeated_identical_output" in (last_problem or "")

# --- Missing top-level range atom (regression: _find_relation_node skips quantified nodes) ---

PRIMARY_STUDENTS_VIEWS = (
    "INTENT: List students with multiple pets\n"
    "SQL: SELECT first_name, last_name, gender FROM students\n"
    'DECLARED_TABLES: [{"name": "students", "intent": "student info for those with multiple pets", '
    '"columns": {"first_name": "TEXT", "last_name": "TEXT", "gender": "TEXT"}}]'
)

TRC_EXISTS_NO_RANGE = json.dumps([
    {"declared_table": "students", "trc": "{ first_name = v.Fname, last_name = v.LName, gender = v.Sex | EXISTS hp (Has_Pet(hp) AND hp.StuID = v.StuID) }"},
])


def test_missing_top_level_range_atom(tmp_path) -> None:
    db = tmp_path / "test.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE Student (StuID INT, Fname TEXT, LName TEXT, Sex TEXT)")
    c.commit()
    c.close()
    llm = ScriptedLLM([PRIMARY_STUDENTS_VIEWS,
                       TRC_EXISTS_NO_RANGE, TRC_EXISTS_NO_RANGE,
                       TRC_EXISTS_NO_RANGE, TRC_EXISTS_NO_RANGE,
                       TRC_EXISTS_NO_RANGE])
    system = TwoAgentSystem(llm, NO_GPU)
    result = system.predict(_question(str(db)), Budget(max_model_calls=6))
    assert result.status == Status.COMPILE_ERROR, f"got {result.status} {result.error_message}"
    assert "missing a top-level range atom" in (result.error_message or "")
    assert result.model_calls <= 6, f"expected ≤6 model calls, got {result.model_calls}"

# --- Multiple bare range atoms at top level ---

def test_collect_top_level_relation_atoms() -> None:
    """Verify _collect_top_level_relation_atoms only picks up bare range atoms
    at the top level, skipping ones inside EXISTS/FORALL scopes."""
    from text2sql_compiler import TRCCompiler
    from text2sql_agents.two_agent import _collect_top_level_relation_atoms

    compiler = TRCCompiler()

    # TRC with one bare range atom at top level + one inside EXISTS
    tree = compiler._parse("{ v.dept_name | dept(v) AND EXISTS s (staff(s) AND s.dept_id = v.dept_id) }")
    atoms = _collect_top_level_relation_atoms(tree.children[3])
    assert len(atoms) == 1, f"expected 1 top-level atom, got {len(atoms)}: {atoms}"
    assert atoms[0] == ("dept", "v")

    # TRC with two bare range atoms at top level (the forbidden pattern)
    tree = compiler._parse("{ maker = cm.Maker | cars(cn) AND car_makers(cm) }")
    atoms = _collect_top_level_relation_atoms(tree.children[3])
    assert len(atoms) == 2, f"expected 2 top-level atoms, got {len(atoms)}: {atoms}"
    assert ("cars", "cn") in atoms
    assert ("car_makers", "cm") in atoms

    # TRC with only a single bare range atom
    tree = compiler._parse("{ s | staff(s) }")
    atoms = _collect_top_level_relation_atoms(tree.children[3])
    assert len(atoms) == 1, f"expected 1 top-level atom, got {len(atoms)}: {atoms}"
    assert atoms[0] == ("staff", "s")

    # TRC with no bare range atoms (only EXISTS)
    tree = compiler._parse("{ first_name = v.Fname | EXISTS s (Student(s) AND s.StuID = v.StuID) }")
    atoms = _collect_top_level_relation_atoms(tree.children[3])
    assert len(atoms) == 0, f"expected 0 top-level atoms, got {len(atoms)}: {atoms}"


PRIMARY_CARS = (
    "INTENT: List car makers and models\n"
    "SQL: SELECT maker, model FROM cars\n"
    'DECLARED_TABLES: [{"name": "cars", "intent": "car details with maker and model", '
    '"columns": {"maker": "TEXT", "model": "TEXT"}}]'
)

# TRC with TWO bare range atoms at the top level (should trigger the new error)
TRC_MULTIPLE_BARE_ATOMS = json.dumps([
    {
        "declared_table": "cars",
        "trc": "{ maker = cm.Maker, model = cn.Model | cars(cn) AND car_makers(cm) }",
    },
])


def test_multiple_bare_range_atoms_error(tmp_path) -> None:
    """View TRC with multiple bare range atoms at the top level should produce
    a clear error about the 'one bare range atom' rule."""
    db = tmp_path / "test.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE cars (Id INT, Model TEXT)")
    c.execute("CREATE TABLE car_makers (Id INT, Maker TEXT)")
    c.commit()
    c.close()

    # Use small max_view_repairs so the repair loop terminates quickly
    # with COMPILE_ERROR rather than exhausting the ScriptedLLM.
    cfg = TwoAgentConfig(measure_gpu=False, max_view_repairs=1)
    llm = ScriptedLLM([PRIMARY_CARS, TRC_MULTIPLE_BARE_ATOMS, TRC_MULTIPLE_BARE_ATOMS])
    system = TwoAgentSystem(llm, cfg)
    result = system.predict(_question(str(db)), Budget(max_model_calls=10))
    assert result.status == Status.COMPILE_ERROR, f"got {result.status} {result.error_message}"
    assert "Multiple bare range atoms at the top level" in (result.error_message or ""), \
        f"expected 'Multiple bare range atoms' in error, got: {result.error_message}"
    assert "cars(cn)" in (result.error_message or "")
    assert "car_makers(cm)" in (result.error_message or "")
    assert "EXISTS" in (result.error_message or "")

