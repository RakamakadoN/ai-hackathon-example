"""Does a paraphrase keep the numbers, negations and content of a verified plan?"""
from __future__ import annotations

import re

from .answers import parse_number

_NEG = re.compile(r"(?<!\w)(?:не|нет|нельзя|без|емес|жоқ|\w+м[ае]й(?:ды|ді)?)(?!\w)", re.I)
_WORD = re.compile(r"[^\W\d_]{4,}")


_SYMBOLS = re.compile(r"\d+(?:[.,]\d+)?|[A-Za-zπΔλ]+|[₀-₉⁰-⁹⁺⁻]+|[+\-−–=/√^·*×<>≤≥→%]")
# Words whose swap reverses the advice.
_TURN = re.compile(r"больш|меньш|умнож|раздел|подел|прибав|слож|вычт|вычит|увелич|уменьш|числител|знаменат|возраст|убыв|"
                   r"неверн|неправильн|верн|правильн|ошиб|недостат|избыт|перв|последн|"
                   r"көбейт|бөл|қос|азайт|шегер|үлкен|кіші|арт|кемі|алым|бөлім|өс|дұрыс|қате|артық|жетіспе", re.I)


def _exact(text):
    symbols = _SYMBOLS.findall(text.replace("−", "-").replace("–", "-"))
    return symbols, [m.casefold() for m in _TURN.findall(text)], len(_NEG.findall(text))


def _numbers(text):
    return {n.value for m in re.finditer(r"\d+(?:[.,]\d+)?", text) if (n := parse_number(m.group()))}


def _stems(text):
    return {w[:5].casefold() for w in _WORD.findall(text)}


def _order(text):
    return [w[:5].casefold() for w in _WORD.findall(text)]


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
        if _exact(a) != _exact(b):
            bad.append("formula_or_direction")
        # Same content words in the same order: swapped roles reverse the meaning.
        if _order(a) != _order(b):
            bad.append("word_order")
        keep = _stems(a)
        if keep and len(keep & _stems(b)) < keep_share * len(keep):
            bad.append("content_lost")
        if _stems(b) and len(_stems(b) - keep - _stems(task)) > (1 - keep_share) * len(_stems(b)):
            bad.append("content_added")
    return sorted(set(bad))
