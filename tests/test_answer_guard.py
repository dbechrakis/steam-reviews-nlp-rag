import unittest
from datetime import date

from steam_review_rag.answer_guard import AnswerGuard, DailyLimitReached


class AnswerGuardTests(unittest.TestCase):
    def setUp(self):
        self.day = date(2026, 12, 22)
        self.guard = AnswerGuard(daily_limit=2, today=lambda: self.day)
        self.calls = 0

    def ask(self, question, fail=False, evidence=("r1", "r2")):
        def generate():
            self.calls += 1
            if fail:
                raise TimeoutError
            return f"answer {self.calls}"

        return self.guard.answer(question, evidence, generate)

    def test_a_repeated_question_makes_no_second_call(self):
        self.assertEqual(self.ask("Calm game?"), self.ask("  calm   GAME?"))
        self.assertEqual((self.calls, self.guard.used), (1, 1))

    def test_other_evidence_needs_a_new_answer(self):
        self.assertNotEqual(self.ask("Calm game?"), self.ask("Calm game?", evidence=("r2", "r1")))

    def test_the_limit_stops_new_questions_until_the_next_day(self):
        self.ask("a")
        with self.assertRaises(TimeoutError):
            self.ask("b", fail=True)
        with self.assertRaises(DailyLimitReached):
            self.ask("c")
        self.assertEqual(self.ask("a"), "answer 1")
        self.assertEqual(self.calls, 2)
        self.day = date(2026, 12, 23)
        self.assertEqual(self.ask("c"), "answer 3")


if __name__ == "__main__":
    unittest.main()
