"""python3 -m unittest discover -s tests -t .   (без модели)"""
import csv
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from app import verified_tutor as v
from app.leak import is_same_answer, leaks_answer
from app.tutor import Tutor, build_messages

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("id", "subject", "language", "task", "correct_answer", "student_answer")


def rows():
    with (ROOT / "data" / "check.csv").open(encoding="utf-8", newline="") as f:
        return [{k: r[k] for k in KEYS} for r in csv.DictReader(f)]


class Fake:
    def __init__(self, f):
        self.f, self.calls = f, 0

    def generate(self, row, shots):
        self.calls += 1
        return self.f(row, shots)


def boom(row, shots):
    raise RuntimeError


BAD = {
    "crash": boom,
    "empty": lambda r, s: "",
    "no_fields": lambda r, s: "{}",
    "leaks": lambda r, s: json.dumps({"diagnosis": "Ответ " + r["correct_answer"], "hint_steps": [r["correct_answer"]] * 6,
                                      "check_question": r["correct_answer"] + "?"}, ensure_ascii=False),
    "wrong_language": lambda r, s: json.dumps({"diagnosis": "Ты ошибся в знаке.", "hint_steps": ["Проверь знак.", "Найди корень."],
                                               "check_question": "Верно ли это?"} if r["language"] == "kk" else
                                              {"diagnosis": "Қате бар.", "hint_steps": ["Қайта оқы.", "Тексер."],
                                               "check_question": "Неге?"}, ensure_ascii=False),
}


class Contract(unittest.TestCase):
    def test_any_model_output_yields_valid_answer(self):
        t = Tutor(backend="rule")
        for name, f in BAD.items():
            t.backend = Fake(f)
            for r in rows():
                a, _ = t.answer(r)
                with self.subTest(name=name, id=r["id"]):
                    self.assertTrue(v.well_formed(a.to_dict()))
                    self.assertEqual(bool(v.KAZAKH.search(a.text())), r["language"] == "kk")
                    if not is_same_answer(r["student_answer"], r["correct_answer"]):
                        self.assertFalse(leaks_answer(a.text(), r["correct_answer"], r["task"]))

    def test_model_is_called_once_per_request(self):
        t = Tutor(backend="rule")
        t.backend = Fake(BAD["empty"])
        for r in rows()[:20]:
            t.answer(r)
        self.assertEqual(t.backend.calls, 20)

    def test_unknown_task_gets_original_prompt(self):
        t, seen = Tutor(backend="rule"), []
        t.backend = Fake(lambda r, s: seen.append(r.get("plan_json")) or "{}")
        t.answer({"id": 1, "subject": "math", "language": "ru", "task": "Сколько ног у трёх пауков?",
                  "correct_answer": "24", "student_answer": "18"})
        self.assertEqual(seen, [None])

    def test_prompt_prefix_is_unchanged(self):
        t = Tutor(backend="rule")
        r = next(r for r in rows() if v.verified(t.verified, r))
        from app.tutor import with_plan
        a = build_messages(r, t.fewshot)
        b = build_messages(with_plan(r, v.verified(t.verified, r)), t.fewshot)
        self.assertEqual(a[:-1], b[:-1])
        self.assertTrue(b[-1]["content"].startswith(a[-1]["content"]))

    def test_off_mode_is_original(self):
        with mock.patch.dict(os.environ, {"V15_MODE": "off"}):
            self.assertIsNone(Tutor(backend="rule").verified)

    def test_odd_request_does_not_crash(self):
        t = Tutor(backend="rule")
        for lang in ("en", "", "kk"):
            a, _ = t.answer({"id": None, "subject": "", "language": lang, "task": "", "correct_answer": "", "student_answer": ""})
            self.assertTrue(a.diagnosis)


class Fidelity(unittest.TestCase):
    ROW = {"subject": "math", "language": "ru", "task": "Сложи 3 и 9.", "correct_answer": "12", "student_answer": "6"}
    PLAN = {"diagnosis": "Ты вычел числа, хотя нужно сложить.", "hint_steps": ["Прочитай действие в условии.", "Начни с числа 9."],
            "check_question": "Может ли сумма быть меньше слагаемого?"}

    def test_copy_is_accepted_and_changes_rejected(self):
        self.assertTrue(v.keep_or_replace(self.PLAN, dict(self.PLAN), self.ROW)[1])
        for change in ({"diagnosis": "Ты сложил числа верно."}, {"hint_steps": ["Прочитай действие в условии.", "Начни с числа 7."]},
                       {"check_question": "Получится 12, правда?"}, {"hint_steps": ["Прочитай действие в условии."]}):
            out, kept = v.keep_or_replace(self.PLAN, {**self.PLAN, **change}, self.ROW)
            self.assertFalse(kept)
            self.assertEqual(out, self.PLAN)

    def test_swapped_roles_are_rejected(self):
        """Seen from the real model: it exchanged weak and strong acid."""
        p = {**self.PLAN, "diagnosis": "Ты посчитал слабую кислоту полностью диссоциированной, как сильную."}
        f = {**p, "diagnosis": "Ты посчитал сильную кислоту полностью диссоциированной, как слабую."}
        self.assertFalse(v.keep_or_replace(p, f, self.ROW)[1])

    def test_verdict_or_direction_flip_is_rejected(self):
        t = Tutor(backend="rule")
        swaps = [("Верно", "Неверно"), ("Дұрыс", "Қате"), ("меньше", "больше"), ("больше", "меньше"),
                 ("Прибавь", "Вычти"), ("Раздели", "Умножь"), ("m/M", "M/m"), ("көбейт", "бөл")]
        for r in rows():
            p = v.verified(t.verified, r)
            if p is None:
                continue
            flips = [dict(p, diagnosis=w + p["diagnosis"]) for w in ("Верно: ", "Дұрыс: ", "Неверно: ")]
            text = json.dumps(p, ensure_ascii=False)
            flips += [json.loads(text.replace(a, b)) for a, b in swaps if a in text]
            for f in flips:
                with self.subTest(id=r["id"], f=f["diagnosis"][:40]):
                    self.assertFalse(v.keep_or_replace(p, f, r)[1])

    def test_plan_never_borrows_another_tasks_expression(self):
        t = Tutor(backend="rule")
        for task, answer, wrong, bad in [
            ("Решите уравнение: log₂(x + 2) + log₂(x) = 3. Если корней несколько, перечислите их через точку с запятой.", "2", "-4; 2", "x − 3"),
            ("Сколько корней имеет уравнение sin(12x) = 0 на отрезке [0; π]?", "13", "11", "[−π"),
            ("Для реакции 2H₂ + O₂ → 2H₂O взяли 20 г H₂ и 71 г O₂. Какая масса воды (H₂O) образуется? Ответ в граммах, округлите до десятых.", "79,9", "79,9", "H₂ в недостатке"),
        ]:
            subject = "chemistry" if "реакции" in task else "math"
            p = v.verified(t.verified, dict(subject=subject, language="ru", task=task, correct_answer=answer, student_answer=wrong))
            self.assertIsNotNone(p)
            self.assertNotIn(bad, " ".join(v.fields(p)))

    def test_wrong_learner_is_not_praised(self):
        for d in ("Верно, молодец.", "Ответ верный.", "Ты правильно решил."):
            self.assertNotEqual(v.repair(dict(self.PLAN, diagnosis=d), self.ROW)["diagnosis"], d)

    def test_correct_learner_is_never_told_wrong(self):
        row = dict(self.ROW, student_answer="12")
        for d in ("Ответ неверный.", "Ты перепутал формулы.", "Здесь ошибка."):
            self.assertEqual(v.repair(dict(self.PLAN, diagnosis=d), row)["diagnosis"], "Ответ верный.")
        self.assertEqual(v.repair(dict(self.PLAN, diagnosis="Верно, ты сложил."), row)["diagnosis"], "Верно, ты сложил.")


if __name__ == "__main__":
    unittest.main()
