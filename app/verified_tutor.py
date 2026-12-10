"""Проверенный разбор задачи (V1.5) рядом с Qwen.

Код строит разбор из открытого train.csv, только если программа темы воспроизвела верный ответ
из запроса. Qwen получает этот разбор и пишет ответ, но код принимает её текст лишь при почти
дословном совпадении, иначе отдаёт сам разбор: содержание на таких темах задаёт разбор. Если тема не подтверждена,
работает обычный путь Qwen, а код чинит лишь формат, язык и вердикт «верно/неверно». Второй языковой модели нет.

V15_MODE: rag (по умолчанию) | off — поведение v1.0.0 без изменений.
"""
from __future__ import annotations

import csv
import re

from app.leak import is_same_answer, leaks_answer
from app.verified.answers import same_answer
from app.verified.engine import NEUTRAL, UNKNOWN_CAUSE, Engine
from app.verified.faithful import faithful
from app.verified.gates import check, fields, leaks, right_language, well_formed
from app.verified.library import Library, case_from_row

KEYS = ("subject", "language", "task", "correct_answer", "student_answer")
KAZAKH = re.compile(r"[әғқңөұүһі]", re.I)
CONFIRMS = {"ru": re.compile(r"(?<!не)(?<!не )(?<!\w)(?:верн|правильн)", re.I), "kk": re.compile(r"дұрыс(?!\s+емес)", re.I)}
DENIES = {"ru": re.compile(r"неверн|неправильн|не\s+(?:\w+\s+)?(?:верн|правильн)|ошиб(?!к\w* нет)", re.I),
          "kk": re.compile(r"дұрыс\s+емес|қате", re.I)}
STARTS_RIGHT = {"ru": re.compile(r"\W*(?:да\W+)?(?:ты\s+)?(?:(?:твой\s+)?ответ\s+)?(?:верн|правильн)", re.I),
                "kk": re.compile(r"\W*(?:иә\W+)?(?:сенің\s+)?(?:жауап\w*\s+)?дұрыс(?!\s+емес)", re.I)}
RIGHT = {
    "ru": {"diagnosis": "Ответ верный.",
           "hint_steps": ["Назови правило, которое привело тебя к результату.",
                          "Объясни, почему это правило подходит к условию задачи."],
           "check_question": "Как ты проверишь свой результат другим способом?"},
    "kk": {"diagnosis": "Жауабың дұрыс.",
           "hint_steps": ["Осы нәтижеге әкелген ережені ата.",
                          "Бұл ереже есептің шартына неге сай келетінін түсіндір."],
           "check_question": "Нәтижеңді басқа тәсілмен қалай тексересің?"},
}


def load(path) -> Engine:
    with open(path, encoding="utf-8", newline="") as f:
        return Engine(Library([case_from_row(r) for r in csv.DictReader(f)]))


def verified(engine: Engine, row: dict) -> dict | None:
    """Разбор, прошедший и проверку V1.5, и проверку утечки из шаблона организатора."""
    if any(not isinstance(row.get(k), str) for k in KEYS) or row["language"] not in NEUTRAL:
        return None
    p = engine.plan(row)
    if p is None or not well_formed(p.answer):
        return None
    joined = " ".join(fields(p.answer))
    if p.state != "CONFIRMED" and leaks_answer(joined, row["correct_answer"], row["task"]):
        return None
    if bool(KAZAKH.search(joined)) != (row["language"] == "kk"):
        return None
    return p.answer


def keep_or_replace(plan: dict, spoken: dict | None, row: dict) -> tuple[dict, bool]:
    """Текст Qwen принимается, только если он цел и сохранил числа, отрицания и смысл разбора."""
    if spoken is None or not well_formed(spoken) or check(spoken, row) \
            or leaks_answer(" ".join(fields(spoken)), row["correct_answer"], row["task"]) \
            or bool(KAZAKH.search(" ".join(fields(spoken)))) != (row["language"] == "kk") \
            or faithful(plan, spoken, row["task"], keep_share=0.8):
        return plan, False
    return spoken, True


def repair(spoken: dict | None, row: dict) -> dict:
    """Путь без подтверждённой темы: оставить текст Qwen, исправить то, что код знает точно."""
    lang = row["language"] if row["language"] in NEUTRAL else "ru"
    same = same_answer(row["student_answer"], row["correct_answer"])
    right = same is True or is_same_answer(row["student_answer"], row["correct_answer"])
    spare = RIGHT[lang] if right else dict(NEUTRAL[lang], diagnosis=UNKNOWN_CAUSE[lang])
    if spoken is None:
        return dict(spare)

    def ok(text):
        return (isinstance(text, str) and re.search(r"\w", text) is not None and right_language(text, lang)
                and (right or not leaks(text, row["correct_answer"], row["task"])))

    diagnosis = spoken["diagnosis"] if ok(spoken["diagnosis"]) else spare["diagnosis"]
    if right and (DENIES[lang].search(diagnosis) or not CONFIRMS[lang].search(diagnosis)):
        diagnosis = spare["diagnosis"]
    if same is False and STARTS_RIGHT[lang].match(diagnosis) and not DENIES[lang].search(diagnosis) \
            and not re.search(r"(?<!\w)(?:но|однако|а|бірақ|алайда)(?!\w)", diagnosis, re.I):
        diagnosis = UNKNOWN_CAUSE[lang]
    hints = [h for h in spoken["hint_steps"] if ok(h)][:4]
    hints += [h for h in spare["hint_steps"] if h not in hints][:max(0, 2 - len(hints))]
    question = spoken["check_question"] if ok(spoken["check_question"]) else spare["check_question"]
    out = {"diagnosis": diagnosis, "hint_steps": hints, "check_question": question}
    if bool(KAZAKH.search(" ".join(fields(out)))) != (lang == "kk"):
        return dict(spare)
    return out
