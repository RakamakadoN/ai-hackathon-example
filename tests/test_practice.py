import unittest
from fastapi.testclient import TestClient
from app.server import app

class PracticeTest(unittest.TestCase):
    def setUp(self):
        self.api = TestClient(app)

    def attempt(self, state=None, result="incorrect", **updates):
        payload = {"task_id":"fraction-1","language":"ru","subject":"math",
                   "topic":"fractions_add","result":result,"state":state,**updates}
        response = self.api.post("/practice/attempt", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_third_and_fourth(self):
        state = None
        for i, expected in enumerate((None, None, "concept", "first_step", None), 1):
            out = self.attempt(state)
            state = out["state"]
            self.assertEqual(state["incorrect_attempts"], i)
            self.assertEqual(out["hint"]["level"] if out["hint"] else None, expected)
            if out["hint"]:
                self.assertIn("знаменател", out["hint"]["text"])
                self.assertNotIn("7/12", out["hint"]["text"])

    def test_blank_does_not_count_or_repeat_hint(self):
        out = self.attempt({"task_id":"fraction-1","incorrect_attempts":3}, "empty")
        self.assertEqual(out["state"]["incorrect_attempts"], 3)
        self.assertIsNone(out["hint"])

    def test_correct_resets(self):
        out = self.attempt({"task_id":"fraction-1","incorrect_attempts":3}, "correct")
        self.assertEqual(out["state"]["incorrect_attempts"], 0)
        self.assertIsNone(out["hint"])

    def test_new_task_resets(self):
        out = self.attempt({"task_id":"other","incorrect_attempts":3})
        self.assertEqual(out["state"], {"task_id":"fraction-1","incorrect_attempts":1})
        self.assertIsNone(out["hint"])

    def test_kazakh_and_mismatched_topic_fallback(self):
        state = {"task_id":"fraction-1","incorrect_attempts":2}
        kk = self.attempt(state, language="kk")
        self.assertIn("бөлім", kk["hint"]["text"])
        fallback = self.attempt(state, subject="physics", topic="fractions_add")
        self.assertNotIn("знаменател", fallback["hint"]["text"])

    def test_no_model_invocation_for_practice(self):
        from unittest.mock import patch
        with patch("app.server.tutor.answer", side_effect=RuntimeError("model unexpectedly called")):
            out = self.attempt({"task_id":"fraction-1","incorrect_attempts":2})
            self.assertEqual(out["hint"]["level"], "concept")

    def test_reject_boolean_or_negative_count(self):
        for invalid in (True,-1):
            r = self.api.post("/practice/attempt", json={"task_id":"a","language":"ru","subject":"math",
                "result":"incorrect","state":{"task_id":"a","incorrect_attempts":invalid}})
            self.assertEqual(r.status_code, 422)

    def test_tutor_contract_unchanged(self):
        r = self.api.post("/tutor", json={"subject":"math","language":"ru","task":"Сложи 1/3 и 1/4",
                                           "correct_answer":"7/12","student_answer":"2/7"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(set(r.json()), {"diagnosis","hint_steps","check_question"})
