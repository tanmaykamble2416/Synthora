"""Stand-in for the Celery dispatcher (Day 10): records what would be published, can refuse.

Nothing is sent anywhere. Tests decide whether the "broker" accepts a message.
"""

import threading
import uuid
from collections.abc import Callable

from app.services.job_dispatch import DispatchError


class FakeDispatcher:
    def __init__(self, *, fail: bool | Callable[[str, uuid.UUID], bool] = False) -> None:
        self._fail = fail
        self._lock = threading.Lock()  # dispatch() runs in a worker thread
        self.sent: list[tuple[str, uuid.UUID]] = []
        self.refused: list[tuple[str, uuid.UUID]] = []

    def dispatch(self, kind: str, job_id: uuid.UUID) -> None:
        refuse = self._fail(kind, job_id) if callable(self._fail) else self._fail
        with self._lock:
            if refuse:
                self.refused.append((kind, job_id))
                raise DispatchError("broker unavailable (fake)")
            self.sent.append((kind, job_id))

    def set_failing(self, fail: bool) -> None:
        self._fail = fail

    def ids(self) -> list[uuid.UUID]:
        return [job_id for _, job_id in self.sent]
