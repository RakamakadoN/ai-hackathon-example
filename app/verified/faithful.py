"""Does a paraphrase keep the numbers, negations and content of a verified plan?"""
from __future__ import annotations

import re

from .answers import parse_number

_NEG = re.compile(r"(?<!\w)(?:не|нет|нельзя|без|емес|жоқ|\w+м[ае]й(?:ды|ді)?)(?!\w)", re.I)
_WORD = re.compile(r"[^\W\d_]{4,}")


def _numbers(text):
    return {n.value for m in re.finditer(r"\d+(?:[.,]\d+)?", text) if (n := parse_number(m.group()))}


def _stems(text):
    return {w[:5].casefold() for w in _WORD.findall(text)}


def faithful(plan: dict, spoken: dict, task: str, keep_share: float = 0.5) -> list[str]:
    """Reasons to reject a paraphrase; numbers, negations and content must survive."""
    bad = []
    if len(plan["hint_steps"]) != len(spoken["hint_steps"]):
        return ["step_count"]
    pairs = [(plan["diagnosis"], spoken["diagnosis"]), *zip(plan["hint_steps"], spoken["hint_steps"]),
             (plan["check_question"], spoken["check_question"])]
    for a, b in pairs:
        if not _numbers(b) <= _numbers(a) | _numbers(task):
            bad.append("new_number")
        if bool(_NEG.search(a)) != bool(_NEG.search(b)):
            bad.append("polarity")
        keep = _stems(a)
        if keep and len(keep & _stems(b)) < keep_share * len(keep):
            bad.append("content_lost")
        if _stems(b) and len(_stems(b) - keep - _stems(task)) > (1 - keep_share) * len(_stems(b)):
            bad.append("content_added")
    return sorted(set(bad))
