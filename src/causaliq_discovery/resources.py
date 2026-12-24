"""Memory-budget admission control for external structure learners."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Condition
from typing import Callable, Iterator

from psutil import virtual_memory

# Fraction of total physical memory available to concurrent bnlearn jobs.
_MEMORY_FRACTION = 0.5

# Estimated R memory per data cell: an R integer factor cell is four
# bytes; the multiplier covers bnlearn caches and transient copies.
_BYTES_PER_CELL = 4
_OVERHEAD_FACTOR = 5

# Fraction of the budget a job may use when backfilling past a blocked
# head-of-line job, so small jobs are not stuck behind large jobs.
_BACKFILL_FRACTION = 0.25


def _total_memory_bytes() -> int:
    """Return total physical memory in bytes."""
    return int(virtual_memory().total)


def _budget_bytes() -> int:
    """Return the bnlearn concurrency budget as a memory fraction.

    Returns:
        Budget in bytes: half of total physical memory.
    """
    return int(_total_memory_bytes() * _MEMORY_FRACTION)


def estimate_job_bytes(n_rows: int, n_columns: int) -> int:
    """Estimate peak memory for one bnlearn job.

    Args:
        n_rows: Number of rows in the learning sample.
        n_columns: Number of variables in the learning sample.

    Returns:
        Estimated bytes required by the job.
    """
    cells = max(0, n_rows) * max(0, n_columns)
    return cells * _BYTES_PER_CELL * _OVERHEAD_FACTOR


class _MemoryAdmission:
    """Weighted FIFO admission control with small-job backfill.

    Waiting jobs are admitted in arrival order when the head job fits
    the remaining budget.  When the head job is blocked, a small job
    that fits may backfill, preventing short jobs from waiting behind
    multi-hour runs.

    Args:
        budget_bytes: Callable returning the admission budget in bytes.
    """

    def __init__(self, budget_bytes: Callable[[], int]) -> None:
        """Initialise admission control with its budget source.

        Args:
            budget_bytes: Callable returning the budget in bytes.
        """
        self._budget_bytes = budget_bytes
        self._condition = Condition()
        self._reserved = 0
        self._waiters: list[tuple[object, int]] = []

    def acquire(self, cost: int) -> None:
        """Wait for budget and reserve ``cost`` bytes.

        A job larger than the whole budget is admitted when no other job
        holds a reservation, so such a job runs alone rather than
        starving.

        Args:
            cost: Estimated bytes required by the job.
        """
        token = object()
        with self._condition:
            self._waiters.append((token, cost))
            try:
                self._wait_for_turn(token)
            except BaseException:
                self._remove_waiter(token)
                self._condition.notify_all()
                raise
            self._remove_waiter(token)
            self._reserved += cost
            self._condition.notify_all()

    def release(self, cost: int) -> None:
        """Release a previous reservation and wake waiting jobs.

        Args:
            cost: Previously reserved bytes to release.
        """
        with self._condition:
            self._reserved = max(0, self._reserved - cost)
            self._condition.notify_all()

    def _wait_for_turn(self, token: object) -> None:
        """Wait until ``token`` is selected for admission.

        Args:
            token: Unique token of the waiting job.
        """
        while self._choose(self._budget_bytes()) is not token:
            self._condition.wait()

    def _remove_waiter(self, token: object) -> None:
        """Remove ``token`` from the waiting list.

        Args:
            token: Unique token of the waiting job.
        """
        self._waiters = [
            waiter for waiter in self._waiters if waiter[0] is not token
        ]

    def _choose(self, budget: int) -> object | None:
        """Return the token of the next waiter allowed to run.

        The head job runs when it fits.  Otherwise a small job that fits
        the remaining budget may backfill.

        Args:
            budget: Current admission budget in bytes.

        Returns:
            Token of the chosen waiter, or None when none can run.
        """
        if not self._waiters:
            return None
        head_token, head_cost = self._waiters[0]
        if self._fits(head_cost, budget):
            return head_token
        limit = int(budget * _BACKFILL_FRACTION)
        for token, cost in self._waiters[1:]:
            if cost <= limit and self._fits(cost, budget):
                return token
        return None

    def _fits(self, cost: int, budget: int) -> bool:
        """Return True when a cost fits the remaining budget.

        Args:
            cost: Estimated bytes required by the waiting job.
            budget: Current admission budget in bytes.

        Returns:
            True if the job may start now.
        """
        return self._reserved == 0 or self._reserved + cost <= budget


_ADMISSION = _MemoryAdmission(_budget_bytes)


@contextmanager
def memory_slot(cost: int) -> Iterator[None]:
    """Admit a job under the memory budget and release it afterwards.

    Args:
        cost: Estimated bytes required by the job.

    Yields:
        None while the memory reservation is held.
    """
    _ADMISSION.acquire(cost)
    try:
        yield
    finally:
        _ADMISSION.release(cost)
