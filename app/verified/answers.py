"""Answer parsing and comparison. Standard library only; learner text is never executed."""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_NUM = r"[+-]?\d{1,30}(?:[.,]\d{1,30})?"
_NUMBER = re.compile(
    rf"(?P<a>{_NUM})(?:/(?P<b>\d{{1,30}}(?:[.,]\d{{1,30}})?))?"
    r"(?:[·*×x]10(?:\^\(?(?P<e1>-?\d{1,2})\)?|(?P<e2>[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3})))?"
    r"(?P<unit>%|[^\W\d_][^\d]{0,14})?"
)
_PLACES = (
    (re.compile(r"десятитысячн|онмыңдық", re.I), 4),
    (re.compile(r"тысячн|мыңдық", re.I), 3),
    (re.compile(r"сотых|сотой|жүздік", re.I), 2),
    (re.compile(r"десятых|десятой|ондық(?!\s*сана)", re.I), 1),
    (re.compile(r"до цел|целых|бүтін(?:ге| санға)", re.I), 0),
)


@dataclass(frozen=True)
class Number:
    value: Fraction
    decimals: int
    unit: str


def canon(text: str) -> str:
    """Canonical spelling for exact comparison: case, spaces, minus signs, decimal comma."""
    t = str(text).strip().casefold()
    t = re.sub(r"[−–—]", "-", t)
    t = re.sub(r"[\s  ]+", "", t)
    return re.sub(r"(?<=\d),(?=\d)", ".", t)


def parse_number(text: str) -> Number | None:
    if not isinstance(text, str) or not 0 < len(text) <= 80:
        return None
    raw = re.sub(r"(?<=\d)[\s  ](?=\d{3}(?!\d))", "", text.strip())
    t = re.sub(r"[\s  ]+", "", re.sub(r"[−–—]", "-", raw))
    m = _NUMBER.fullmatch(t)
    if not m:
        return None
    try:
        a = Fraction(m["a"].replace(",", "."))
        if m["b"]:
            a /= Fraction(m["b"].replace(",", "."))
        e = m["e1"] if m["e1"] is not None else (m["e2"].translate(_SUP) if m["e2"] else None)
        dec = len(re.split("[.,]", m["a"])[1]) if re.search("[.,]", m["a"]) else 0
        if e is not None:
            a *= Fraction(10) ** int(e)
            dec -= int(e)
        if m["b"]:
            dec = 99  # exact fraction: no rounding tolerance
    except (ValueError, ZeroDivisionError):
        return None
    return Number(a, dec, (m["unit"] or "").casefold())


def places_from_task(task: str) -> int | None:
    """Rounding the task asks for, or None when it does not say."""
    for pattern, places in _PLACES:
        if pattern.search(task):
            return places
    return None


def matches(candidate, text: str, task: str = "") -> bool:
    """Does a computed candidate equal a written answer, allowing only requested rounding?"""
    if isinstance(candidate, bool) or candidate is None:
        return False
    if isinstance(candidate, str):
        return canon(candidate) == canon(text)
    n = parse_number(text)
    if n is None:
        return False
    if isinstance(candidate, float):
        if not isfinite(candidate):
            return False
        exact = False
        c = Fraction(candidate)
    else:
        c = Fraction(candidate)
        exact = c.denominator == 1
    if exact or n.decimals == 99:
        return abs(c - n.value) <= Fraction(1, 10**9)
    asked = places_from_task(task)
    d = n.decimals if asked is None else max(asked, n.decimals)
    tol = Fraction(1, 2) * Fraction(10) ** (-d)
    return abs(c - n.value) <= tol * Fraction(1000001, 1000000) + Fraction(1, 10**12)


def same_answer(a: str, b: str) -> bool | None:
    """True/False when decidable; None when the two spellings cannot be compared safely."""
    if canon(a) == canon(b):
        return True
    x, y = parse_number(a), parse_number(b)
    if x is None or y is None:
        return None
    if x.unit != y.unit:
        return None  # 10 m/s against 36 km/h needs a unit rule, not a guess
    if x.value == y.value:
        return True
    scale = max(abs(x.value), abs(y.value))
    if abs(x.value - y.value) * 200 <= scale and x.decimals != y.decimals:
        return None  # possibly the same value rounded differently
    return False
