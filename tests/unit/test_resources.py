"""Unit tests for memory-budget admission control."""

import threading
from typing import Any

import pytest

from causaliq_discovery.resources import (
    _BYTES_PER_CELL,
    _MEMORY_FRACTION,
    _OVERHEAD_FACTOR,
    _budget_bytes,
    _MemoryAdmission,
    _total_memory_bytes,
    estimate_job_bytes,
    memory_slot,
)


# estimate_job_bytes scales with rows and columns.
def test_estimate_job_bytes_scales_with_dimensions() -> None:
    expected = 10 * 5 * _BYTES_PER_CELL * _OVERHEAD_FACTOR
    assert estimate_job_bytes(10, 5) == expected


# estimate_job_bytes clamps negative dimensions to zero.
def test_estimate_job_bytes_negative_dimensions_zero() -> None:
    assert estimate_job_bytes(-1, 5) == 0
    assert estimate_job_bytes(5, -1) == 0


# total_memory_bytes returns the physical memory total.
def test_total_memory_bytes_reads_psutil(mocker: Any) -> None:
    fake = mocker.MagicMock()
    fake.total = 8 * 1024**3
    mocker.patch(
        "causaliq_discovery.resources.virtual_memory",
        return_value=fake,
    )
    assert _total_memory_bytes() == 8 * 1024**3


# budget_bytes is a fraction of total physical memory.
def test_budget_bytes_is_fraction_of_total_memory(mocker: Any) -> None:
    total = 1000 * 1024 * 1024
    mocker.patch(
        "causaliq_discovery.resources._total_memory_bytes",
        return_value=total,
    )
    assert _budget_bytes() == int(total * _MEMORY_FRACTION)


# memory_slot reserves and releases memory on the global admission.
def test_memory_slot_reserves_and_releases(mocker: Any) -> None:
    admission = _MemoryAdmission(lambda: 100)
    mocker.patch("causaliq_discovery.resources._ADMISSION", admission)
    with memory_slot(40):
        assert admission._reserved == 40
    assert admission._reserved == 0


# memory_slot releases its reservation when the body raises.
def test_memory_slot_releases_on_exception(mocker: Any) -> None:
    admission = _MemoryAdmission(lambda: 100)
    mocker.patch("causaliq_discovery.resources._ADMISSION", admission)
    with pytest.raises(RuntimeError):
        with memory_slot(40):
            raise RuntimeError("boom")
    assert admission._reserved == 0


# A job larger than the budget runs alone when idle.
def test_memory_admission_allows_oversized_job_when_idle() -> None:
    admission = _MemoryAdmission(lambda: 100)
    admission.acquire(150)
    assert admission._reserved == 150
    admission.release(150)
    assert admission._reserved == 0


# A second job waits until enough budget is released.
def test_memory_admission_waits_for_budget_release() -> None:
    admission = _MemoryAdmission(lambda: 100)
    admission.acquire(60)
    entered = threading.Event()

    def worker() -> None:
        admission.acquire(60)
        entered.set()
        admission.release(60)

    thread = threading.Thread(target=worker)
    thread.start()
    assert not entered.wait(timeout=0.05)
    admission.release(60)
    assert entered.wait(timeout=5)
    thread.join(timeout=5)


# _choose returns None when no jobs are waiting.
def test_memory_admission_choose_empty_returns_none() -> None:
    admission = _MemoryAdmission(lambda: 100)
    assert admission._choose(100) is None


# _choose selects the head waiter when it fits.
def test_memory_admission_choose_head_when_it_fits() -> None:
    admission = _MemoryAdmission(lambda: 100)
    head = object()
    admission._waiters = [(head, 60)]
    assert admission._choose(100) is head


# _choose backfills a small waiter when the head job is blocked.
def test_memory_admission_choose_backfills_small_job() -> None:
    admission = _MemoryAdmission(lambda: 100)
    admission._reserved = 80
    head = object()
    small = object()
    admission._waiters = [(head, 40), (small, 10)]
    assert admission._choose(100) is small


# _choose returns None when the head and all smaller jobs do not fit.
def test_memory_admission_choose_none_when_all_blocked() -> None:
    admission = _MemoryAdmission(lambda: 100)
    admission._reserved = 80
    head = object()
    large = object()
    admission._waiters = [(head, 40), (large, 30)]
    assert admission._choose(100) is None


# acquire cleans up its waiter when interrupted while waiting.
def test_memory_admission_acquire_cleans_up_on_exception(
    mocker: Any,
) -> None:
    admission = _MemoryAdmission(lambda: 100)
    mocker.patch.object(
        admission,
        "_wait_for_turn",
        side_effect=KeyboardInterrupt(),
    )
    with pytest.raises(KeyboardInterrupt):
        admission.acquire(10)
    assert admission._waiters == []
    assert admission._reserved == 0
