"""Decide what may be said to a learner, and how strongly.

CERTIFIED   the program reproduces the reference AND one misconception reproduces the
            learner's wrong answer -> name that misconception.
CONFIRMED   the learner's answer equals the reference, topic certified -> confirm and explain.
TOPIC_ONLY  the program reproduces the reference, the error is unexplained -> teach the topic,
            say openly that the cause is unknown.
MODEL       outside verified knowledge -> the unchanged Qwen path, output gated.
ABSTAIN     nothing passed the checks -> a fixed neutral message, counted as a refusal.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .answers import matches, same_answer
from .gates import check
from .library import Library
from .programs import load

THRESHOLD = 0.80
MAX_PROGRAM_TASK = 1000  # the longest open task is 236 characters; parsers never see more than this

UNKNOWN_CAUSE = {
    "ru": "Итог пока не сходится. По одному ответу нельзя сказать, на каком шаге возникла ошибка.",
    "kk": "Нәтиже әзірге сәйкес келмейді. Бір ғана жауапқа қарап, қатенің қай қадамда кеткенін айту мүмкін емес.",
}
UNDECIDED = {
    "ru": "Запись ответа не удалось надёжно сравнить с проверкой. Пройди решение по шагам.",
    "kk": "Жауаптың жазылуын сенімді түрде тексеру мүмкін болмады. Шешімді қадамдап қарап шық.",
}
CONFIRM = {"ru": "Ответ верный.", "kk": "Жауабың дұрыс."}
NEUTRAL = {
    "ru": {"diagnosis": UNDECIDED["ru"],
           "hint_steps": ["Выпиши, что дано и что нужно найти.",
                          "Назови правило, которое связывает эти величины, и проверь, подходит ли оно к условию."],
           "check_question": "Как ты проверишь свой результат другим способом?"},
    "kk": {"diagnosis": UNDECIDED["kk"],
           "hint_steps": ["Не берілгенін және нені табу керегін жазып ал.",
                          "Осы шамаларды байланыстыратын ережені ата және оның шартқа сай келетінін тексер."],
           "check_question": "Нәтижеңді басқа тәсілмен қалай тексересің?"},
}


@dataclass(frozen=True)
class Certificate:
    topic: str
    reference: bool = False
    causes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Result:
    state: str
    answer: dict
    topic: str | None = None
    cause: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


def _many(v):
    return v if isinstance(v, (list, tuple)) else (v,)


def certify(program, topic: str, row: dict) -> Certificate:
    """Does the topic's program really describe this task? The reference answer is the witness."""
    none = Certificate(topic)
    if program is None or len(row["task"]) > MAX_PROGRAM_TASK or len(row["correct_answer"]) > 200:
        return none
    try:
        x = program.extract(row["task"], row["language"])
        if x is None or not any(matches(v, row["correct_answer"], row["task"])
                                for v in _many(program.solve(x))):
            return none
    except Exception:  # a program reads untrusted text: any failure, recursion included, is an abstention
        return none
    causes = []
    for name, f in program.bugs.items():
        try:
            if any(matches(v, row["student_answer"], row["task"]) for v in _many(f(x))):
                causes.append(name)
        except Exception:
            continue
    return Certificate(topic, True, tuple(causes))


class Engine:
    def __init__(self, library: Library, fallback=None, realizer=None, programs=load,
                 threshold: float = THRESHOLD):
        self.library, self.fallback, self.realizer = library, fallback, realizer
        self.programs, self.threshold = programs, threshold

    def plan(self, row: dict) -> Result | None:
        """Verified plan without any model, or None when the task is outside verified knowledge."""
        route = self.library.route(row["subject"], row["language"], row["task"], self.threshold)
        if route is None:
            return None
        cert = certify(self.programs(row["subject"]).get(route.topic), route.topic, row)
        if not cert.reference:
            return None
        same = same_answer(row["student_answer"], row["correct_answer"])
        lang, cause = row["language"], None
        if same is True:
            state, statuses = "CONFIRMED", ["correct"]
        elif len(cert.causes) == 1:
            state, cause, statuses = "CERTIFIED", cert.causes[0], [cert.causes[0]]
        else:
            state = "TOPIC_ONLY"
            statuses = sorted(self.programs(row["subject"])[route.topic].bugs)
        for status in statuses:
            w = self.library.wording(row["subject"], lang, route.topic, status, row["task"])
            if w is None:
                continue
            diagnosis, hints, question = w
            if state == "TOPIC_ONLY":
                diagnosis = (UNKNOWN_CAUSE if same is False else UNDECIDED)[lang]
            elif not diagnosis and state == "CONFIRMED":
                diagnosis = CONFIRM[lang]
            if len(hints) == 1:
                hints = (*hints, NEUTRAL[lang]["hint_steps"][1])
            question = question or NEUTRAL[lang]["check_question"]
            a = {"diagnosis": diagnosis, "hint_steps": list(hints), "check_question": question}
            if not check(a, row, trusted_language=True):
                return Result(state, a, route.topic, cause)
        return None
