"""Unit tests for cross-job data cache helpers."""

import threading
from typing import Any

from causaliq_discovery.data_cache import (
    _DATA_CACHE,
    _cache_key,
    _parse_sample_size_value,
    clear_data_cache,
    load_cached_data,
    load_cached_reference,
    required_max_sample_size,
)


# Unparseable or non-positive sample-size values return None.
def test_parse_sample_size_value_invalid_returns_none() -> None:
    assert _parse_sample_size_value(None) is None
    assert _parse_sample_size_value(True) is None
    assert _parse_sample_size_value(0) is None
    assert _parse_sample_size_value(-5) is None
    assert _parse_sample_size_value(3.5) is None
    assert _parse_sample_size_value("abc") is None
    assert _parse_sample_size_value(["100"]) is None


# Plain integer values and integer strings are parsed directly.
def test_parse_sample_size_value_integer() -> None:
    assert _parse_sample_size_value(100) == 100
    assert _parse_sample_size_value("100") == 100


# Numeric-suffix strings are parsed with decimal multipliers.
def test_parse_sample_size_value_suffix_strings() -> None:
    assert _parse_sample_size_value("1K") == 1000
    assert _parse_sample_size_value("10k") == 10000
    assert _parse_sample_size_value("5M") == 5000000


# Suffix strings with a non-numeric prefix parse as None.
def test_parse_sample_size_value_bad_suffix_returns_none() -> None:
    assert _parse_sample_size_value("abcK") is None
    assert _parse_sample_size_value("1.5M") is None


# Cache keys differ when variable type overrides differ.
def test_cache_key_sensitive_to_variable_types() -> None:
    key_none = _cache_key("data.csv", None)
    key_vt = _cache_key("data.csv", {"A": "continuous"})
    assert key_none != key_vt
    assert _cache_key("data.csv", None) == key_none
    assert _cache_key("data.csv", {"A": "continuous"}) == key_vt


# required_max_sample_size returns the max of unsorted sizes.
def test_required_max_unsorted_sizes() -> None:
    assert required_max_sample_size([200, 100, 50], None) == 200


# Unknown sample sizes return None (whole file is then loaded).
def test_required_max_none_when_unknown() -> None:
    assert required_max_sample_size(None, None) is None
    assert required_max_sample_size([], None) is None


# Matrix sample sizes are combined regardless of their order.
def test_required_max_from_matrix() -> None:
    class DummyContext:
        matrix = {"network": ["a"], "sample_size": [50, 200, 100]}

    assert required_max_sample_size(None, DummyContext()) == 200


# Suffix-string matrix values are parsed for the maximum size.
def test_required_max_matrix_suffix_strings() -> None:
    class DummyContext:
        matrix = {"sample_size": ["1K", "10K"]}

    assert required_max_sample_size(None, DummyContext()) == 10000


# Unparseable matrix values are ignored and current sizes count.
def test_required_max_ignores_unparseable_matrix_values() -> None:
    class DummyContext:
        matrix = {"sample_size": ["abc", 100]}

    assert required_max_sample_size([300], DummyContext()) == 300


# A context without a matrix attribute does not break the helper.
def test_required_max_context_without_matrix() -> None:
    class DummyContext:
        pass

    assert required_max_sample_size([10], DummyContext()) == 10


# clear_data_cache empties the module-level cache.
def test_clear_data_cache_empties() -> None:
    _DATA_CACHE["k"] = object()  # type: ignore[assignment]
    clear_data_cache()
    assert _DATA_CACHE == {}


# load_cached_reference reads the reference BN once per path.
def test_load_cached_reference_reads_once(mocker) -> None:
    fake_bn = object()
    mock_read = mocker.patch(
        "causaliq_discovery.data_cache.read_bn",
        return_value=fake_bn,
    )
    clear_data_cache()
    first = load_cached_reference("ref.xdsl")
    second = load_cached_reference("ref.xdsl")
    assert first is second
    assert mock_read.call_count == 1


# load_cached_reference keeps different paths independent.
def test_load_cached_reference_separate_paths(mocker) -> None:
    fake_bn = object()
    mocker.patch(
        "causaliq_discovery.data_cache.read_bn",
        return_value=fake_bn,
    )
    clear_data_cache()
    first = load_cached_reference("a.xdsl")
    second = load_cached_reference("b.xdsl")
    assert first is second  # same fake object from the mock
    assert _DATA_CACHE == {}


# load_cached_data reads ten times max size when row_sample active.
def test_load_cached_data_row_sample_reads_ten_times(mocker) -> None:
    fake_numpy = mocker.MagicMock()
    fake_numpy.data.shape = (1000, 2)
    captured = {}

    def fake_read(data, variable_types, max_rows=None):
        captured["max_rows"] = max_rows
        return fake_numpy, {}

    mocker.patch(
        "causaliq_discovery.data_cache.read_data", side_effect=fake_read
    )
    clear_data_cache()
    load_cached_data("data.csv", None, [50], None, randomise=["row_sample"])
    assert captured["max_rows"] == 500


# load_cached_data reads exactly max size without row_sample.
def test_load_cached_data_plain_reads_max_size(mocker) -> None:
    fake_numpy = mocker.MagicMock()
    fake_numpy.data.shape = (100, 2)
    captured = {}

    def fake_read(data, variable_types, max_rows=None):
        captured["max_rows"] = max_rows
        return fake_numpy, {}

    mocker.patch(
        "causaliq_discovery.data_cache.read_data", side_effect=fake_read
    )
    clear_data_cache()
    load_cached_data("data.csv", None, [50], None, randomise=None)
    assert captured["max_rows"] == 50


# Every caller receives its own working copy over the cached dataset.
def test_load_cached_data_returns_a_working_copy(mocker) -> None:
    fake_numpy = mocker.MagicMock()
    fake_numpy.data.shape = (100, 2)
    copies = [object(), object()]
    fake_numpy.copy_working_state.side_effect = copies
    mock_read = mocker.patch(
        "causaliq_discovery.data_cache.read_data",
        return_value=(fake_numpy, {}),
    )
    clear_data_cache()

    first = load_cached_data("data.csv", None, [50], None)
    second = load_cached_data("data.csv", None, [50], None)

    assert [first, second] == copies
    assert mock_read.call_count == 1


# A cached dataset large enough is reused rather than read again.
def test_load_cached_data_reuses_large_enough_cache(mocker) -> None:
    fake_numpy = mocker.MagicMock()
    fake_numpy.data.shape = (500, 2)
    mock_read = mocker.patch(
        "causaliq_discovery.data_cache.read_data",
        return_value=(fake_numpy, {}),
    )
    clear_data_cache()

    load_cached_data("data.csv", None, [500], None)
    load_cached_data("data.csv", None, [100], None)

    assert mock_read.call_count == 1


# A later job needing more rows re-reads the file at the larger size.
def test_load_cached_data_rereads_for_larger_size(mocker) -> None:
    small = mocker.MagicMock()
    small.data.shape = (50, 2)
    large = mocker.MagicMock()
    large.data.shape = (500, 2)
    mock_read = mocker.patch(
        "causaliq_discovery.data_cache.read_data",
        side_effect=[(small, {}), (large, {})],
    )
    clear_data_cache()

    load_cached_data("data.csv", None, [50], None)
    load_cached_data("data.csv", None, [500], None)

    assert mock_read.call_count == 2
    assert mock_read.call_args.args[2] == 500


# A whole-file read is reused for later whole-file requests.
def test_load_cached_data_reuses_complete_read(mocker) -> None:
    fake_numpy = mocker.MagicMock()
    fake_numpy.data.shape = (100, 2)
    mock_read = mocker.patch(
        "causaliq_discovery.data_cache.read_data",
        return_value=(fake_numpy, {}),
    )
    clear_data_cache()

    load_cached_data("data.csv", None, None, None)
    load_cached_data("data.csv", None, None, None)

    assert mock_read.call_count == 1


# A whole-file request reloads a partial cache.
def test_load_cached_data_complete_read_replaces_partial(mocker) -> None:
    small = mocker.MagicMock()
    small.data.shape = (50, 2)
    full = mocker.MagicMock()
    full.data.shape = (500, 2)
    mock_read = mocker.patch(
        "causaliq_discovery.data_cache.read_data",
        side_effect=[(small, {}), (full, {})],
    )
    clear_data_cache()

    load_cached_data("data.csv", None, [50], None)
    load_cached_data("data.csv", None, None, None)

    assert mock_read.call_count == 2


# Concurrent loads of the same dataset perform a single read.
def test_load_cached_data_serialises_concurrent_reads(
    mocker: Any,
) -> None:
    calls: list[int] = []
    started = threading.Event()
    release = threading.Event()
    fake_numpy = mocker.MagicMock()
    fake_numpy.data.shape = (10, 2)

    def fake_read(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        started.set()
        release.wait(timeout=5)
        return fake_numpy, {}

    mocker.patch(
        "causaliq_discovery.data_cache.read_data",
        side_effect=fake_read,
    )
    clear_data_cache()
    first = threading.Thread(
        target=load_cached_data,
        args=("data.csv", None, [10], None),
    )
    first.start()
    assert started.wait(timeout=5)
    second = threading.Thread(
        target=load_cached_data,
        args=("data.csv", None, [10], None),
    )
    second.start()
    release.set()
    first.join(timeout=5)
    second.join(timeout=5)
    assert len(calls) == 1
