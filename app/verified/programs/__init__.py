"""Executable subject programs: topic -> (extract, solve, bugs)."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Callable, Mapping

SUBJECTS = ("math", "physics", "chemistry", "informatics")


@dataclass(frozen=True)
class Program:
    """extract(task, language) -> params or None; solve/bugs(params) -> value or list of values.

    A value is an int, Fraction, float, or an exact answer string. bugs maps the open
    corpus error_type to the misconception that would produce the learner's wrong answer.
    """

    extract: Callable[[str, str], dict | None]
    solve: Callable[[dict], object]
    bugs: Mapping[str, Callable[[dict], object]] = field(default_factory=dict)


def load(subject: str) -> Mapping[str, Program]:
    if subject not in SUBJECTS:
        return {}
    return import_module(f".{subject}", __package__).PROGRAMS
