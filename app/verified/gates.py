"""Checks every delivered answer must pass. A failed check is an abstention, not a retry."""
from __future__ import annotations

import re

from .answers import canon, parse_number

_N = re.compile(r"[+\-−–]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")
_WORDS = {
    0: "ноль нуль нөл", 1: "один одна одно одному бір", 2: "два две двум екі", 3: "три трём трем үш",
    4: "четыре четырём төрт", 5: "пять пяти бес", 6: "шесть шести алты", 7: "семь семи жеті",
    8: "восемь восьми сегіз", 9: "девять девяти тоғыз", 10: "десять десяти он",
    11: "одиннадцать", 12: "двенадцать двенадцати", 13: "тринадцать", 14: "четырнадцать",
    15: "пятнадцать", 16: "шестнадцать", 17: "семнадцать", 18: "восемнадцать",
    19: "девятнадцать", 20: "двадцать двадцати жиырма",
}
_KK = re.compile(r"[әғқңөұүһі]", re.I)
_RU_ONLY_HINT = re.compile(r"(?<![\w\-²³⁺⁻₀-₉)])(?:ты|нужно|если|чтобы|потому|ответ|верно|неверно|найди|проверь)\b", re.I)
_FOREIGN = re.compile(r"[֐-ۿ぀-ヿ㐀-鿿가-힯]")


def fields(a: dict) -> list[str]:
    return [a["diagnosis"], *a["hint_steps"], a["check_question"]]


def well_formed(a) -> bool:
    return (isinstance(a, dict) and isinstance(a.get("diagnosis"), str) and a["diagnosis"].strip() != ""
            and isinstance(a.get("check_question"), str) and a["check_question"].strip() != ""
            and isinstance(a.get("hint_steps"), list) and 2 <= len(a["hint_steps"]) <= 4
            and all(isinstance(h, str) and re.search(r"\w", h) for h in a["hint_steps"]))


def _values(text: str):
    for m in _N.finditer(text):
        n = parse_number(m.group().replace(" ", ""))
        if n:
            yield n


def leaks(text: str, answer: str, task: str) -> bool:
    """The reference appears as a number, rounded value, number word or literal string."""
    a = parse_number(answer)
    if re.fullmatch(r"(?=.*[A-F])[0-9A-F]+", answer.strip()) or (a is None and answer.strip().isalpha()):
        find = re.compile(rf"(?<!\w){re.escape(answer.strip())}(?!\w)", re.I).search
        return find(text) is not None and find(task) is None
    if a is None:
        c = canon(answer)
        return len(c) > 1 and c in canon(text) and c not in canon(task)
    if any(abs(n.value) == abs(a.value) for n in _values(task)):
        return False  # a given quantity: naming it cannot be distinguished from quoting the task
    for n in _values(text):
        if abs(n.value) == abs(a.value):
            return True
        if n.decimals and a.value and abs(abs(n.value) - abs(a.value)) * 200 < abs(a.value):
            return True
    words = _WORDS.get(a.value.numerator) if a.value.denominator == 1 else None
    # Kazakh "бір/он" and Russian "один" are also ordinary words, so 0-1 and 10 stay numeric only.
    if words and a.value not in (0, 1, 10):
        return re.search(rf"(?<!\w)(?:{'|'.join(words.split())})(?!\w)", text, re.I) is not None
    return False


def right_language(text: str, language: str) -> bool:
    """Coarse detector of wrong-language text; it does not certify grammar."""
    if _FOREIGN.search(text):
        return False
    if language == "ru":
        return not _KK.search(re.sub(r"\b[ij]\b", "", text))
    return not _RU_ONLY_HINT.search(text)


def check(a: dict, row: dict, trusted_language: bool = False) -> list[str]:
    """Names of failed checks; an empty list means deliverable."""
    if not well_formed(a):
        return ["shape"]
    bad = []
    if any(leaks(t, row["correct_answer"], row["task"]) for t in fields(a)):
        bad.append("leak")
    if not trusted_language and not all(right_language(t, row["language"]) for t in fields(a)):
        bad.append("language")
    return bad
