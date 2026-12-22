"""Limits what visitors can spend on the answer provider: one daily total for the process, and no second call for a repeated question.

Kept in memory, so a restart starts the count again and two processes count separately.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime

DEFAULT_DAILY_LIMIT = 200
CACHED_ANSWERS = 256
LIMIT_MESSAGE = (
    "Today's limit for AI-written answers has been reached. "
    "Your retrieved reviews remain available. Try again tomorrow."
)

Key = tuple[str, tuple[str, ...]]


class DailyLimitReached(Exception):
    """No provider call was made, because the daily total is used up."""


def _today() -> date:
    return datetime.now(UTC).date()


class AnswerGuard:
    def __init__(self, daily_limit: int | None = None, today: Callable[[], date] = _today):
        self.daily_limit = int(os.getenv("ANSWER_DAILY_LIMIT", DEFAULT_DAILY_LIMIT)) if daily_limit is None else daily_limit
        self.today = today
        self.day = today()
        self.used = 0
        self.answers: OrderedDict[Key, str] = OrderedDict()
        self.lock = threading.Lock()

    def answer(self, question: str, evidence: Iterable[str], generate: Callable[[], str]) -> str:
        """The stored answer, or a new one if the day still has room. A failed call counts, because it reached the provider.

        The evidence is part of the key, because the citation numbers of an answer point at it.
        """
        key = (" ".join(question.split()).casefold(), tuple(evidence))
        with self.lock:
            if key in self.answers:
                self.answers.move_to_end(key)
                return self.answers[key]
            if self.today() != self.day:
                self.day, self.used = self.today(), 0
            if self.used >= self.daily_limit:
                raise DailyLimitReached
            self.used += 1
        text = generate()
        with self.lock:
            self.answers[key] = text
            while len(self.answers) > CACHED_ANSWERS:
                self.answers.popitem(last=False)
        return text
