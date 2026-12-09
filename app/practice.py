"""Offline hints for a school practice client, independent of the contest route.

The client supplies a grading result and its previous per-task state. No raw
student answer, answer key, model call, or server-side persistence is needed.
"""
from typing import Annotated, Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

router = APIRouter(prefix="/practice", tags=["practice"])
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=96)]
Subject = Literal["math", "physics", "chemistry", "informatics"]
Language = Literal["ru", "kk"]

SUBJECT_HINTS = {
    "math": {
        "ru": ("Вспомни правило для этого действия.", "Запиши, что известно, и выполни только первое действие по правилу."),
        "kk": ("Осы амалдың ережесін еске түсір.", "Берілгендерді жазып, ереже бойынша тек бірінші амалды орында."),
    },
    "physics": {
        "ru": ("Какая физическая величина связывает то, что известно, с тем, что нужно найти?",
               "Выпиши данные с единицами измерения. Затем запиши формулу без подстановки."),
        "kk": ("Берілгендер мен ізделінді шаманы қандай заң байланыстырады?",
               "Берілгендерді өлшем бірліктерімен жаз. Содан кейін формуланы сандарды қоймай жаз."),
    },
    "chemistry": {
        "ru": ("Уточни, что требуется найти: массу, количество вещества или число частиц.",
               "Выпиши известную величину и её единицу. Определи, в какую единицу её нужно перевести."),
        "kk": ("Нені табу керек екенін анықта: массаны ма, зат мөлшерін бе, әлде бөлшектер санын ба?",
               "Белгілі шаманы өлшем бірлігімен жаз. Оны қай бірлікке түрлендіру керегін анықта."),
    },
    "informatics": {
        "ru": ("Проверь, в каком порядке выполняются операции.", "Запиши значения переменных в начале и вручную выполни первую строку."),
        "kk": ("Амалдардың орындалу ретін тексер.", "Айнымалылардың бастапқы мәндерін жаз да, бірінші жолды қолмен орында."),
    },
}

TOPIC_HINTS = {
    ("math", "fractions_add"): {
        "ru": ("Для сложения дробей сначала сделай знаменатели одинаковыми.",
               "Найди общее кратное знаменателей и перепиши обе дроби с этим знаменателем. Пока не складывай."),
        "kk": ("Бөлшектерді қосар алдында олардың бөлімдерін бірдей ет.",
               "Бөлімдердің ортақ еселігін тап та, екі бөлшекті сол бөліммен жаз. Әзірге қоспа."),
    },
    ("physics", "newton_force"): {
        "ru": ("Вспомни второй закон Ньютона. Связанные с силой величины здесь не складываются.",
               "Выпиши массу и ускорение с единицами. Запиши второй закон Ньютона, не выполняя вычисление."),
        "kk": ("Ньютонның екінші заңын еске түсір. Күшке қатысты шамаларды бұл жерде қоспайды.",
               "Масса мен үдеуді өлшем бірліктерімен жаз. Есептемей, Ньютонның екінші заңының формуласын жаз."),
    },
    ("chemistry", "reaction_ratio"): {
        "ru": ("Соотношение веществ берут из коэффициентов, а не из индексов в формулах.",
               "Найди коэффициенты перед нужными веществами в уравнении и запиши их отношение без расчёта."),
        "kk": ("Заттардың қатынасын формуладағы индекстер емес, теңдеудегі коэффициенттер көрсетеді.",
               "Теңдеудегі қажет заттардың коэффициенттерін тауып, есептемей олардың қатынасын жаз."),
    },
    ("informatics", "python_index"): {
        "ru": ("Индекс в Python отсчитывается от нуля.", "Подпиши индекс первого элемента и пронумеруй остальные. Значение пока не выписывай."),
        "kk": ("Python-да индекс нөлден басталады.", "Алғашқы элементтің индексін белгіле де, қалғандарын ретімен нөмірле. Мәнін әзірге жазба."),
    },
}


class PracticeState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: Identifier
    incorrect_attempts: Annotated[int, Field(strict=True, ge=0, le=1000)] = 0


class Attempt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: Identifier
    language: Language
    subject: Subject
    topic: Identifier | None = None
    result: Literal["correct", "incorrect", "empty"]
    state: PracticeState | None = None


class Hint(BaseModel):
    level: Literal["concept", "first_step"]
    text: str


class AttemptResponse(BaseModel):
    state: PracticeState
    hint: Hint | None = None


@router.post("/attempt", response_model=AttemptResponse)
def practice_attempt(attempt: Attempt) -> AttemptResponse:
    previous = attempt.state
    count = previous.incorrect_attempts if previous and previous.task_id == attempt.task_id else 0
    hint = None
    if attempt.result == "correct":
        count = 0
    elif attempt.result == "incorrect":
        count = min(count + 1, 1000)
        if count in (3, 4):
            pair = TOPIC_HINTS.get((attempt.subject, attempt.topic), SUBJECT_HINTS[attempt.subject])[attempt.language]
            hint = Hint(level="concept" if count == 3 else "first_step", text=pair[count - 3])
    return AttemptResponse(
        state=PracticeState(task_id=attempt.task_id, incorrect_attempts=count), hint=hint
    )
