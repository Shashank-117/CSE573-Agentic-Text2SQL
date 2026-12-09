"""Tests for the TRC <-> SQL view compiler and decompiler.

Two kinds of checks:

1. Exact-output assertions on the generated SQL / TRC text.
2. Execution equivalence: run the gold SQL and the compiled view against
   the same in-memory SQLite database and compare result sets.  TRC has
   set semantics, so results are compared as sets of rows.
"""

from __future__ import annotations

import sqlite3

import pytest

from text2sql_compiler.sql_to_trc import SQLToTRCDecompiler, SQLToTRCError
from text2sql_compiler.trc_to_sql import TRCCompilationError, TRCCompiler
from text2sql_compiler.schemas import TRCExpression

COMPILER = TRCCompiler()
DECOMPILER = SQLToTRCDecompiler()

_SCHEMA_SQL = """
CREATE TABLE Employee (
    id INTEGER PRIMARY KEY,
    name TEXT,
    dept_id INTEGER,
    salary REAL,
    manager_id INTEGER
);
CREATE TABLE Department (
    id INTEGER PRIMARY KEY,
    name TEXT
);
INSERT INTO Employee (id, name, dept_id, salary, manager_id) VALUES
    (1, 'Alice', 10, 50000.0, NULL),
    (2, 'Bob',   10, 75000.0, 1),
    (3, 'Caro',  20, 90000.0, 1),
    (4, 'Dan',   NULL, 40000.0, 2);
INSERT INTO Department (id, name) VALUES
    (10, 'Sales'),
    (20, 'Eng');
"""


def _trc(text: str) -> TRCExpression:
    return TRCExpression(text=text, free_vars=[])


def _exec_equivalence(trc_text: str, gold_sql: str) -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(_SCHEMA_SQL)
        conn.execute(COMPILER.compile(_trc(trc_text), "v_under_test"))
        gold = {tuple(row) for row in conn.execute(gold_sql).fetchall()}
        got = {
            tuple(row)
            for row in conn.execute("SELECT * FROM v_under_test").fetchall()
        }
        assert got == gold
    finally:
        conn.close()


class TestCompilerOutput:
    def test_simple_range(self) -> None:
        out = COMPILER.compile(_trc("{ t | Employee(t) }"), "v_emp")
        assert out.startswith('CREATE VIEW "v_emp" AS')
        assert 'SELECT DISTINCT "t".*\nFROM "Employee" AS "t"' in out
        assert "WHERE" not in out

    def test_column_projection(self) -> None:
        out = COMPILER.compile(_trc("{ v.name | Employee(v) }"), "v")
        assert '"v"."name"' in out

    def test_rename_projection(self) -> None:
        out = COMPILER.compile(_trc("{ emp = v.name | Employee(v) }"), "v")
        assert '"v"."name" AS "emp"' in out

    def test_multi_column_projection(self) -> None:
        out = COMPILER.compile(
            _trc("{ v.name, v.dept_id | Employee(v) AND v.salary > 50000 }"), "v"
        )
        assert '"v"."name"' in out
        assert '"v"."dept_id"' in out
        assert out.index('"v"."name"') < out.index('"v"."dept_id"')

    def test_multi_column_mixed(self) -> None:
        out = COMPILER.compile(
            _trc("{ emp = v.name, dept_name = v.dept_name | Employee(v) }"), "v"
        )
        assert '"v"."name" AS "emp"' in out
        assert '"v"."dept_name"' in out

    def test_multi_column_all_renames(self) -> None:
        out = COMPILER.compile(
            _trc("{ emp = v.name, dept = v.department | Employee(v) }"), "v"
        )
        assert '"v"."name" AS "emp"' in out
        assert '"v"."department" AS "dept"' in out
    def test_selection(self) -> None:
        out = COMPILER.compile(_trc("{ t | Employee(t) AND t.salary > 50000 }"), "v")
        assert 'WHERE ("t"."salary" > 50000)' in out

    def test_string_literal_escaping(self) -> None:
        out = COMPILER.compile(_trc("{ t | Employee(t) AND t.name = 'O\\'Brien' }"), "v")
        assert "'O''Brien'" in out
        out2 = COMPILER.compile(_trc('{ t | Employee(t) AND t.name = "Sales" }'), "v")
        assert "'Sales'" in out2

    def test_null_comparisons(self) -> None:
        out = COMPILER.compile(_trc("{ t | Employee(t) AND t.manager_id = NULL }"), "v")
        assert '"t"."manager_id" IS NULL' in out
        out = COMPILER.compile(_trc("{ t | Employee(t) AND t.manager_id != NULL }"), "v")
        assert '"t"."manager_id" IS NOT NULL' in out

    def test_numeric_types(self) -> None:
        out = COMPILER.compile(_trc("{ t | Employee(t) AND t.salary > 50000.5 }"), "v")
        assert "> 50000.5" in out

    def test_boolean_connectives(self) -> None:
        text = (
            "{ t | Employee(t) AND (t.salary > 60000 OR t.dept_id = 20) "
            "AND NOT (t.name = 'Dan') }"
        )
        out = COMPILER.compile(_trc(text), "v")
        assert '("t"."salary" > 60000)' in out
        assert "OR" in out
        assert "NOT (" in out

    def test_implication(self) -> None:
        out = COMPILER.compile(
            _trc("{ t | Employee(t) AND ((t.dept_id = 10) -> (t.salary > 60000)) }"), "v"
        )
        assert "((NOT (" in out and "OR (" in out

    def test_arithmetic_precedence(self) -> None:
        out = COMPILER.compile(
            _trc("{ t | Employee(t) AND t.salary * 2 + 1000 > 100000 }"), "v"
        )
        assert '((("t"."salary" * 2) + 1000) > 100000)' in out

    def test_exists_join(self) -> None:
        text = (
            "{ t | Employee(t) AND EXISTS d "
            "(Department(d) AND d.id = t.dept_id AND d.name = 'Sales') }"
        )
        out = COMPILER.compile(_trc(text), "v")
        assert "EXISTS (" in out
        assert 'FROM "Department" AS "d"' in out
        assert '("d"."id" = "t"."dept_id")' in out

    def test_not_exists_anti_join(self) -> None:
        out = COMPILER.compile(
            _trc(
                "{ t | Employee(t) AND NOT EXISTS d "
                "(Department(d) AND d.id = t.dept_id) }"
            ),
            "v",
        )
        assert "NOT EXISTS (" in out

    def test_forall_implication(self) -> None:
        out = COMPILER.compile(
            _trc(
                "{ d | Department(d) AND FORALL e "
                "(Employee(e) -> e.dept_id != d.id) }"
            ),
            "v",
        )
        assert "NOT EXISTS (" in out
        assert 'FROM "Employee" AS "e"' in out
        assert 'NOT (("e"."dept_id' in out

    def test_unicode_operators(self) -> None:
        out = COMPILER.compile(_trc("{ t | Employee(t) \u2227 t.salary > 50000 }"), "v")
        assert "WHERE" in out
        out = COMPILER.compile(
            _trc(
                "{ t | Employee(t) AND \u2203 d "
                "(Department(d) \u2227 d.id = t.dept_id) }"
            ),
            "v",
        )
        assert "EXISTS (" in out

    def test_distinct_flag(self) -> None:
        out = TRCCompiler(distinct=False).compile(_trc("{ t | Employee(t) }"), "v")
        assert 'SELECT "t".*' in out
        assert "DISTINCT" not in out

    def test_grammar_header_examples_compile(self) -> None:
        examples = [
            "{ t | Employee(t) }",
            "{ t | Employee(t) AND t.salary > 50000 }",
            '{ t | Employee(t) AND EXISTS s (Department(s) '
            'AND s.dept_name = "Sales" AND s.dept_id = t.dept_id) }',
            "{ t | Employee(t) AND NOT EXISTS d "
            "(Dependent(d) AND d.emp_id = t.emp_id) }",
            "{ d | Department(d) AND FORALL e "
            "(Employee(e) -> EXISTS x (Employee(x) AND x.dept_id = d.dept_id)) }",
        ]
        for example in examples:
            COMPILER.compile(_trc(example), "v_example")


class TestCompilerValidation:
    def test_valid_is_empty(self) -> None:
        assert COMPILER.validate(_trc("{ t | Employee(t) AND t.salary > 1 }")) == []

    def test_no_range_atom(self) -> None:
        errors = COMPILER.validate(_trc("{ t | t.salary > 1 }"))
        assert len(errors) == 1
        assert "no range atom" in errors[0]

    def test_multiple_range_atoms(self) -> None:
        errors = COMPILER.validate(_trc("{ t | Employee(t) AND Department(t) }"))
        assert "multiple range atoms" in errors[0]

    def test_unranged_quantified_variable(self) -> None:
        errors = COMPILER.validate(
            _trc("{ t | Employee(t) AND EXISTS x (x.id = t.id) }")
        )
        assert "no range atom" in errors[0]

    def test_intersection_unsupported(self) -> None:
        errors = COMPILER.validate(
            _trc(
                "{ t | Employee(t) AND NOT EXISTS x "
                "(Employee(x) AND Employee(t) AND x.id > t.id) }"
            )
        )
        assert "intersection" in errors[0]

    def test_paren_mismatch_is_parse_error(self) -> None:
        errors = COMPILER.validate(_trc("{ t | Employee(t"))
        assert "parse error" in errors[0]

    def test_forall_without_implication(self) -> None:
        errors = COMPILER.validate(
            _trc("{ t | Employee(t) AND FORALL x (x.id > 1) }")
        )
        assert "FORALL" in errors[0]

    def test_compile_raises_on_invalid(self) -> None:
        with pytest.raises(TRCCompilationError):
            COMPILER.compile(_trc("{ t | t.salary > 1 }"), "v")

    def test_out_of_scope_variable_in_exists(self) -> None:
        """A variable referenced inside an EXISTS body that is bound by a *different*
        sibling EXISTS (not an enclosing one) must raise a scoping error."""
        trc = (
            "{ maker=cm.Maker, model=cn.Model, weight=cd.Weight | "
            "car_names(cn) AND "
            "exists cd (cars_data(cd) AND cn.MakeId = cd.Id) AND "
            "exists ml (model_list(ml) AND cn.Model = ml.Model) AND "
            "exists cm (car_makers(cm) AND ml.Maker = cm.Id) }"
        )
        with pytest.raises(TRCCompilationError) as exc_info:
            COMPILER.compile(_trc(trc), "v")
        assert "ml" in str(exc_info.value) and "not in scope" in str(exc_info.value)

    def test_undefined_variable_in_forall(self) -> None:
        """A variable referenced inside a FORALL body that was never introduced
        by any range atom must raise a clear error."""
        trc = (
            "{ d | Department(d) AND FORALL e "
            "(Employee(e) -> e.dept_id = ml.some_col) }"
        )
        with pytest.raises(TRCCompilationError) as exc_info:
            COMPILER.compile(_trc(trc), "v")
        assert "ml" in str(exc_info.value) and "never introduced" in str(exc_info.value)

    def test_projection_var_cannot_join_due_to_nested_scope(self) -> None:
        """A projection variable whose EXISTS references a variable from an
        enclosing quantifier cannot be converted to a top-level JOIN, because
        that variable is only visible inside the nested scope.  The compiler
        must raise a clear compile error rather than generating invalid SQL."""
        trc = (
            "{ maker = cm.Maker, model = cn.Model | "
            "car_names(cn) AND "
            "exists cl (model_list(cl) AND cn.Model = cl.Model AND "
            "exists cm (car_makers(cm) AND cl.Maker = cm.Id)) }"
        )
        with pytest.raises(TRCCompilationError) as exc_info:
            COMPILER.compile(_trc(trc), "v")
        msg = str(exc_info.value)
        assert "cm" in msg, f"expected 'cm' in error message: {msg}"
        assert "cannot be converted" in msg, f"expected 'cannot be converted' in: {msg}"
        assert "cl" in msg, f"expected 'cl' in error message: {msg}"

    def test_projection_var_join_with_only_top_level_vars(self) -> None:
        """A projection variable whose EXISTS body references only variables
        visible at the top level (the free variable or other joined vars)
        should still be converted to a JOIN successfully."""
        trc = (
            "{ emp_name = t.name, dept_name = d.name | Employee(t) AND "
            "EXISTS d (Department(d) AND d.id = t.dept_id AND d.name = 'Sales') }"
        )
        out = COMPILER.compile(_trc(trc), "v")
        assert "JOIN" in out
        assert "EXISTS" not in out

class TestExecutionEquivalence:
    @pytest.mark.parametrize(
        "trc_text, gold_sql",
        [
            ("{ t | Employee(t) }", "SELECT * FROM Employee"),
            (
                "{ t | Employee(t) AND t.salary > 60000 }",
                "SELECT * FROM Employee WHERE salary > 60000",
            ),
            (
                "{ t | Employee(t) AND t.salary >= 50000 AND t.salary <= 80000 }",
                "SELECT * FROM Employee WHERE salary >= 50000 AND salary <= 80000",
            ),
            (
                "{ t | Employee(t) AND EXISTS d (Department(d) "
                "AND d.id = t.dept_id AND d.name = 'Sales') }",
                "SELECT e.* FROM Employee e JOIN Department d "
                "ON d.id = e.dept_id WHERE d.name = 'Sales'",
            ),
            (
                "{ t | Employee(t) AND NOT EXISTS d "
                "(Department(d) AND d.id = t.dept_id) }",
                "SELECT e.* FROM Employee e WHERE NOT EXISTS "
                "(SELECT 1 FROM Department d WHERE d.id = e.dept_id)",
            ),
            (
                "{ t | Employee(t) AND (t.dept_id = 10 OR t.dept_id = 20) }",
                "SELECT * FROM Employee WHERE dept_id = 10 OR dept_id = 20",
            ),
            (
                "{ t | Employee(t) AND t.manager_id = NULL }",
                "SELECT * FROM Employee WHERE manager_id IS NULL",
            ),
            (
                "{ t | Employee(t) AND t.manager_id != NULL }",
                "SELECT * FROM Employee WHERE manager_id IS NOT NULL",
            ),
            (
                "{ t | Employee(t) AND t.salary * 2 > 100000 }",
                "SELECT * FROM Employee WHERE salary * 2 > 100000",
            ),
            (
                "{ t | Employee(t) AND t.name != 'Alice' }",
                "SELECT * FROM Employee WHERE name != 'Alice'",
            ),
            (
                "{ t | Employee(t) AND TRUE }",
                "SELECT * FROM Employee",
            ),
            (
                "{ t | Employee(t) AND NOT (t.dept_id = 10) }",
                "SELECT * FROM Employee WHERE NOT (dept_id = 10)",
            ),
            # Multi-column projections
            (
                "{ t.name, t.dept_id | Employee(t) AND t.salary > 50000 }",
                "SELECT name, dept_id FROM Employee WHERE salary > 50000",
            ),
            (
                "{ name = t.name, dept = t.dept_id | Employee(t) AND t.salary > 50000 }",
                "SELECT name, dept_id FROM Employee WHERE salary > 50000",
            ),
            (
                "{ name = t.name, dept_id = t.dept_id | Employee(t) }",
                "SELECT name, dept_id FROM Employee",
            ),
        ],
    )
    def test_exec_equivalence(self, trc_text: str, gold_sql: str) -> None:
        _exec_equivalence(trc_text, gold_sql)

class TestDecompiler:
    def test_simple(self) -> None:
        result = DECOMPILER.decompile("SELECT * FROM Employee")
        assert result.text == "{ t | Employee(t) }"
        assert result.free_vars == ["t"]

    def test_projection_is_set_semantics(self) -> None:
        result = DECOMPILER.decompile(
            "SELECT DISTINCT name FROM Employee WHERE salary > 50000"
        )
        assert result.text == "{ t | Employee(t) AND (t.salary > 50000) }"

    def test_order_by_is_ignored(self) -> None:
        result = DECOMPILER.decompile("SELECT * FROM Employee ORDER BY salary")
        assert result.text == "{ t | Employee(t) }"

    def test_join_with_where_on_joined_table(self) -> None:
        sql = (
            "SELECT e.name FROM Employee e JOIN Department d ON e.dept_id = d.id "
            "WHERE d.name = 'Sales'"
        )
        result = DECOMPILER.decompile(sql)
        assert result.text == (
            "{ t | Employee(t) AND (EXISTS b (Department(b) "
            "AND (t.dept_id = b.id) AND (b.name = 'Sales'))) }"
        )

    def test_join_condition_not_referencing_join_table_is_hoisted(self) -> None:
        sql = (
            "SELECT e.name FROM Employee e JOIN Department d "
            "ON e.dept_id = d.id AND e.salary > 60000"
        )
        result = DECOMPILER.decompile(sql)
        assert result.text == (
            "{ t | Employee(t) AND (EXISTS b (Department(b) "
            "AND (t.dept_id = b.id))) AND (t.salary > 60000) }"
        )

    def test_not_exists(self) -> None:
        sql = (
            "SELECT * FROM Employee e WHERE NOT EXISTS "
            "(SELECT 1 FROM Department d WHERE d.id = e.dept_id)"
        )
        result = DECOMPILER.decompile(sql)
        assert result.text == (
            "{ t | Employee(t) AND (NOT EXISTS b "
            "(Department(b) AND (b.id = t.dept_id))) }"
        )

    def test_in_subquery(self) -> None:
        result = DECOMPILER.decompile(
            "SELECT * FROM Employee WHERE dept_id IN (SELECT id FROM Department)"
        )
        assert result.text == (
            "{ t | Employee(t) AND (EXISTS b "
            "(Department(b) AND (b.id = t.dept_id))) }"
        )

    def test_in_list(self) -> None:
        result = DECOMPILER.decompile("SELECT * FROM Employee WHERE dept_id IN (10, 20)")
        assert result.text == (
            "{ t | Employee(t) AND ((t.dept_id = 10) OR (t.dept_id = 20)) }"
        )

    def test_between(self) -> None:
        result = DECOMPILER.decompile(
            "SELECT * FROM Employee WHERE salary BETWEEN 50000 AND 70000"
        )
        assert result.text == (
            "{ t | Employee(t) AND ((t.salary >= 50000) AND (t.salary <= 70000)) }"
        )

    def test_is_null(self) -> None:
        result = DECOMPILER.decompile("SELECT * FROM Employee WHERE manager_id IS NULL")
        assert result.text == "{ t | Employee(t) AND (t.manager_id = NULL) }"

    def test_is_not_null(self) -> None:
        result = DECOMPILER.decompile(
            "SELECT * FROM Employee WHERE manager_id IS NOT NULL"
        )
        assert result.text == "{ t | Employee(t) AND (t.manager_id != NULL) }"

    def test_arithmetic(self) -> None:
        result = DECOMPILER.decompile("SELECT * FROM Employee WHERE salary * 2 > 100000")
        assert result.text == "{ t | Employee(t) AND ((t.salary * 2) > 100000) }"

    def test_free_var_avoids_collision(self) -> None:
        result = DECOMPILER.decompile("SELECT t FROM Employee")
        assert result.text == "{ r | Employee(r) }"

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT COUNT(*) FROM Employee",
            "SELECT * FROM Employee GROUP BY dept_id",
            "SELECT * FROM Employee LIMIT 5",
            "SELECT * FROM Employee e LEFT JOIN Department d ON e.dept_id = d.id",
            "SELECT * FROM Employee WHERE name LIKE 'A%'",
            "SELECT * FROM Employee UNION SELECT * FROM Employee",
            "SELECT * FROM (SELECT * FROM Employee)",
        ],
    )
    def test_unsupported_sql(self, sql: str) -> None:
        with pytest.raises(SQLToTRCError):
            DECOMPILER.decompile(sql)

class TestRoundTrip:
    """SQL -> TRC -> SQL: the decompiled TRC must execute identically."""

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM Employee",
            "SELECT * FROM Employee WHERE salary > 60000",
            "SELECT * FROM Employee WHERE salary > 40000",
            "SELECT e.* FROM Employee e JOIN Department d ON e.dept_id = d.id "
            "WHERE d.name = 'Sales'",
            "SELECT e.* FROM Employee e JOIN Department d ON e.dept_id = d.id "
            "AND e.salary > 60000",
            "SELECT * FROM Employee WHERE dept_id IN (10, 20)",
            "SELECT * FROM Employee WHERE dept_id IN (SELECT id FROM Department)",
            "SELECT * FROM Employee WHERE salary BETWEEN 50000 AND 70000",
            "SELECT * FROM Employee WHERE manager_id IS NULL",
            "SELECT * FROM Employee WHERE manager_id IS NOT NULL",
            "SELECT * FROM Employee WHERE NOT EXISTS "
            "(SELECT 1 FROM Department d WHERE d.id = Employee.dept_id)",
            "SELECT * FROM Employee WHERE salary * 2 > 100000",
            "SELECT * FROM Employee WHERE (dept_id = 10 OR dept_id = 20) "
            "AND salary > 50000",
            "SELECT * FROM Employee ORDER BY salary",
        ],
    )
    def test_round_trip(self, sql: str) -> None:
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(_SCHEMA_SQL)
            trc = DECOMPILER.decompile(sql)
            conn.execute(COMPILER.compile(trc, "v_rt"))
            gold = {tuple(row) for row in conn.execute(sql).fetchall()}
            got = {tuple(row) for row in conn.execute("SELECT * FROM v_rt").fetchall()}
            assert got == gold
        finally:
            conn.close()
