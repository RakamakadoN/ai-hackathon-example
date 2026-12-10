"""Case library: route a task to a known topic and reuse reviewed tutor wording.

Built only from the open training corpus. Wording that depends on another task's numbers is
re-bound to this task's numbers when the corpus proves the binding, otherwise it is dropped.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

NUM = re.compile(r"\d+(?:[.,]\d+)?")
WORD = re.compile(r"[^\W\d_][\w₀-₉⁰-⁹]*")
MINUS = "-−–"
# Fragments whose meaning is lost when only digits are masked: x − 3, [−π; π], e^(−2x), (x).
FRAGMENT = re.compile(r"[a-zа-я]?[+\-−–]#|\[[^\[\]]*\]|\^?\([^()]*\)", re.I)
SHIFT = re.compile(r"\bx\s*[+\-−–]\s*\d+(?:[.,]\d+)?")
FORMULA = re.compile(r"[A-Z][A-Za-z₀-₉⁰-⁹⁺⁻]*")
LIMITING = re.compile(r"недостат|избыт|жетіспе|артық", re.I)
# Distinct corpus tasks needed before wording counts as task-independent.
MIN_SUPPORT, MIN_SUPPORT_NO_DIGITS = 3, 2


@dataclass(frozen=True)
class Case:
    subject: str
    language: str
    topic: str
    status: str  # "correct" or the corpus error_type
    task: str
    diagnosis: str
    hints: tuple[str, ...]
    check: str


@dataclass(frozen=True)
class Route:
    topic: str
    similarity: float


def case_from_row(r: dict) -> Case:
    status = "correct" if r["is_correct"] == "true" else r["error_type"]
    # " | " with spaces: a bare "|" also occurs inside formulas such as |z| = 5.
    hints = tuple(h.strip() for h in r["ref_hints"].split(" | ") if h.strip())
    return Case(r["subject"], r["language"], r["topic"], status, r["task"],
                r["ref_diagnosis"].strip(), hints, r["ref_check"].strip())


def _vector(text: str) -> dict[str, float]:
    s = re.sub(r"\s+", " ", NUM.sub("#", text.casefold()))[:2000]
    c = Counter(s[i:i + 4] for i in range(len(s) - 3))
    norm = math.sqrt(sum(v * v for v in c.values())) or 1.0
    return {k: v / norm for k, v in c.items()}


def _cos(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def _words(text: str) -> set[str]:
    return {w.casefold() for w in WORD.findall(text)}


def _fragments(text: str) -> set[str]:
    t = re.sub(r"\s+", "", NUM.sub("#", text)).replace("−", "-").replace("–", "-")
    return {m.casefold() for m in FRAGMENT.findall(t)}


def _squeeze(text: str) -> str:
    return re.sub(r"\s+", "", text).replace("−", "-").replace("–", "-")


def _quantities(task: str) -> list[tuple[str, bool]]:
    """Numbers of the task with a flag: is this one negative (a unary minus before it)?"""
    out = []
    for m in NUM.finditer(task):
        i = m.start()
        minus = i > 0 and task[i - 1] in MINUS
        # "−20 °C", "= −4", "(−3" but not "x−5" or "32 − 27".
        out.append((m.group(), minus and (i == 1 or not (task[i - 2].isalnum() or task[i - 2] in ")]"))))
    return out


class Library:
    def __init__(self, cases):
        self._buckets = defaultdict(list)  # (subject, language) -> [(case, vector)]
        for c in cases:
            self._buckets[c.subject, c.language].append((c, _vector(c.task)))
        self._texts = defaultdict(lambda: defaultdict(list))  # group -> masked text -> [(text, task)]
        for (_, lang), items in self._buckets.items():
            for c, _v in items:
                for t in (c.diagnosis, *c.hints, c.check):
                    self._texts[lang, c.topic, c.status][NUM.sub("#", t)].append((t, c.task))

    def _ranked(self, subject, language, task):
        q = _vector(task)
        return sorted(((_cos(q, v), c) for c, v in self._buckets.get((subject, language), ())),
                      key=lambda x: -x[0])

    def route(self, subject: str, language: str, task: str, threshold: float) -> Route | None:
        ranked = self._ranked(subject, language, task)
        if not ranked or ranked[0][0] < threshold:
            return None
        return Route(ranked[0][1].topic, ranked[0][0])

    def wording(self, subject, language, topic, status, task):
        """(diagnosis, hints, check) for this task; a field that cannot be bound is empty."""
        near = [c for _, c in self._ranked(subject, language, task)
                if c.topic == topic and c.status == status][:25]
        if not near:
            return None
        mine = _words(task)

        def bind(case, text):
            # A word shared by the text and its own task but absent here belongs to that task.
            if (_words(text) & _words(case.task)) - mine:
                return ""
            return self._bind(language, topic, status, text, task)

        diagnosis = next((b for c in near if (b := bind(c, c.diagnosis))), "")
        check = next((b for c in near if (b := bind(c, c.check))), "")
        # Keep one case's hints together; prefer the nearest case whose hints all survive.
        options = [tuple(b for h in c.hints if (b := bind(c, h))) for c in near]
        full = [o for c, o in zip(near, options) if len(o) == len(c.hints)]
        hints = full[0] if full else max(options, key=len)
        return diagnosis, hints[:4], check

    def _bind(self, language, topic, status, text, task) -> str:
        seen = self._texts[language, topic, status][NUM.sub("#", text)]
        twins = [(s, t) for s, t in seen if NUM.sub("#", t) == NUM.sub("#", task)]
        # All supporting tasks first; failing that, only those with this task's exact wording.
        return self._bind_to(seen, text, task) or self._bind_to(twins, text, task)

    @staticmethod
    def _bind_to(seen, text, task) -> str:
        need = MIN_SUPPORT if NUM.search(text) else MIN_SUPPORT_NO_DIGITS
        if len({t for _, t in seen}) < need or _foreign(text, [t for _, t in seen], task):
            return ""
        mine, numbers = _quantities(task), NUM.findall(text)
        theirs = [_quantities(t) for _, t in seen]
        out = []
        for i, n in enumerate(numbers):
            column = [NUM.findall(s)[i] for s, _ in seen]
            if len(set(column)) == 1:
                # A constant of the topic, unless it is merely the value all these tasks share.
                if all(n in [v for v, _ in q] for q in theirs) and n not in [v for v, _ in mine]:
                    return ""
                out.append(n)
                continue
            slots = [j for j in range(len(mine))
                     if all(j < len(q) and q[j] == (v, mine[j][1]) for v, q in zip(column, theirs))]
            if not slots:
                return ""
            out.append(mine[slots[0]][0])
        it = iter(out)
        bound = NUM.sub(lambda _m: next(it), text)
        # A written expression must be one the task contains.
        whole = _squeeze(task)
        # unless every case of the topic uses the same example and their tasks do not contain it.
        fixed = len({s for s, _ in seen}) == 1
        if any((e := _squeeze(m.group())) not in whole and not (fixed and not any(e in _squeeze(t) for _, t in seen))
               for m in SHIFT.finditer(bound)):
            return ""
        shifts = [_squeeze(m.group()) for m in SHIFT.finditer(bound)]
        if not fixed and len(set(shifts)) < len(shifts):
            return ""
        # "20 °C" while the task says "−20 °C".
        for m in re.findall(r"(?:^|\s)([-−–]?\d+(?:[.,]\d+)?\s*°C)", bound):
            e = _squeeze(m)
            inside = re.search(rf"(?<![-\d,.]){re.escape(e)}", whole)
            if not inside and not (fixed and not any(re.search(rf"(?<![\d,.]){re.escape(e.lstrip('-'))}", _squeeze(t)) for _, t in seen)):
                return ""
        return bound


def _foreign(text: str, tasks: list[str], task: str) -> bool:
    """The text belongs to a narrower family than the topic: its tasks share what this one lacks."""
    shared = set.intersection(*(_fragments(t) for t in tasks)) - _fragments(task)
    if shared and re.search(r"[A-Za-zπ]", text):
        return True
    unknown = {f for f in FORMULA.findall(text) if f not in task}
    if unknown and set.intersection(*(_words(t) for t in tasks)) - _words(task):
        return True
    # Which reagent runs out depends on the amounts, not on the wording.
    return bool(LIMITING.search(text) and FORMULA.search(text))
