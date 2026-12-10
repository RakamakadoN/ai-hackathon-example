"""Поля ответа и готовность сервиса."""
import unittest
from unittest import mock

from app.tutor import parse_answer


class Fields(unittest.TestCase):
    def test_non_text_fields_never_reach_the_learner(self):
        a = parse_answer('{"diagnosis":"d","hint_steps":["h",{"step":"x"},null,7],"check_question":null}')
        self.assertEqual((a.hint_steps, a.check_question), (["h"], ""))
        self.assertEqual(parse_answer('{"diagnosis":"d","hint_steps":["h"],"check_question":["q"]}').check_question, "")


try:
    import fastapi  # noqa: F401
    from app import server
except ImportError:
    server = None


@unittest.skipIf(server is None, "нет fastapi")
class Service(unittest.TestCase):
    def status(self, url, **get):
        with mock.patch.object(server, "LLAMA_URL", url), mock.patch("requests.get", **get):
            r = server.health()
            return getattr(r, "status_code", 200)

    def test_health_follows_the_model(self):
        ok, loading = mock.Mock(ok=True), mock.Mock(ok=False)
        self.assertEqual(self.status("http://m", return_value=ok), 200)
        self.assertEqual(self.status("http://m", return_value=loading), 503)
        self.assertEqual(self.status("http://m", side_effect=OSError), 503)
        self.assertEqual(self.status(None, side_effect=AssertionError), 200)

    def test_numeric_fields_are_accepted(self):
        r = server.TutorRequest(subject="math", language="ru", task="t", correct_answer=12, student_answer=1.5)
        self.assertEqual((r.correct_answer, r.student_answer), ("12", "1.5"))
