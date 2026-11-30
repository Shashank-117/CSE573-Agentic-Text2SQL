"""Shared data types for the TRC compiler (extracted from Text2SQL schemas)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TRCExpression:
    """A Tuple Relational Calculus expression describing a required view."""

    text: str
    free_vars: list[str] = field(default_factory=list)