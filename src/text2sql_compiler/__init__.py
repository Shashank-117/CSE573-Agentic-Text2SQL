"""TRC compiler and SQL→TRC decompiler (deterministic, classical symbolic).

The compiler translates Tuple Relational Calculus expressions into
SQL CREATE VIEW statements. The decompiler converts SQL (the subset
supported by the TRC grammar) back into canonical TRC form for
training-data generation.

Both operate on the grammar defined in ``trc_compiler/trc.lark``.
"""

from __future__ import annotations

from .sql_to_trc import SQLToTRCDecompiler, SQLToTRCError
from .trc_to_sql import TRCCompilationError, TRCCompiler

__all__ = [
    "TRCCompiler",
    "TRCCompilationError",
    "SQLToTRCDecompiler",
    "SQLToTRCError",
]