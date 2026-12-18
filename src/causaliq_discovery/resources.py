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
    """Weighted FIFO admission control for memory-heavy jobs.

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
        self._next_ticket = 0
        self._serving = 0

    def acquire(self, cost: int) -> None:
        """Wait for budget and reserve ``cost`` bytes.

        A job larger than the whole budget is admitted when no other job
        holds a reservation, so such a job runs alone rather than
        starving.

        Args:
            cost: Estimated bytes required by the job.
        """
        budget = self._budget_bytes()
        with self._condition:
            ticket = self._next_ticket
            self._next_ticket += 1
            while ticket != self._serving or not self._fits(cost, budget):
                self._condition.wait()
            self._reserved += cost
            self._serving += 1
            self._condition.notify_all()

    def release(self, cost: int) -> None:
        """Release a previous reservation and wake waiting jobs.

        Args:
            cost: Previously reserved bytes to release.
        """
        with self._condition:
            self._reserved = max(0, self._reserved - cost)
            self._condition.notify_all()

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
