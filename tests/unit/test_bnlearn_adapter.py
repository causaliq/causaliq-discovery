"""Unit tests for BnlearnAdapter."""

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest
from causaliq_core.r.exceptions import RRuntimeError

from causaliq_discovery.algorithms.bnlearn import (
    BnlearnAdapter,
    _build_hybrid_call,
    _build_r_script,
    _build_simple_call,
    _column_code_lookup,
    _filter_score_params,
    _parse_hc_trace,
    _r_literal,
    _sorted_rank_lookup,
    _write_temp_datafile,
)
from causaliq_discovery.errors import (
    LearningInputError,
    LearningInternalError,
    LearningMemoryError,
    LearningTimeoutError,
)
from causaliq_discovery.variable_type import VariableType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Remove temporary datafiles created by convert_input under test.
@pytest.fixture(autouse=True)
def _clean_temp_datafiles() -> Iterator[None]:
    before = set(Path(tempfile.gettempdir()).glob("causaliq_*.csv"))
    yield
    for path in set(Path(tempfile.gettempdir()).glob("causaliq_*.csv")):
        if path not in before:
            path.unlink(missing_ok=True)


def _datafile_header(data_file: str) -> str:
    """Return the header line of a written CSV datafile."""
    return Path(data_file).read_text(encoding="utf-8").splitlines()[0]


class _MockData:
    """Minimal stand-in for causaliq_data.NumPy."""

    def __init__(
        self,
        sample: np.ndarray,
        nodes: tuple[str, ...],
        dstype: str,
        order: tuple[int, ...] | None = None,
        categories: Any = None,
    ) -> None:
        self.sample = sample
        self.nodes = nodes
        self.dstype = dstype
        self.categories = categories
        self.N = sample.shape[0]
        self.order = order if order is not None else tuple(range(len(nodes)))
        self.ext_to_orig = {n: n for n in nodes}
        self.orig_to_ext = {n: n for n in nodes}

    def get_order(self) -> tuple[str, ...]:
        """Return external names in process order."""
        return tuple(self.orig_to_ext[self.nodes[i]] for i in self.order)


def _continuous_data(n_rows: int = 5) -> _MockData:
    """Return a small continuous two-node dataset."""
    rng = np.random.default_rng(0)
    sample = rng.standard_normal((n_rows, 2))
    return _MockData(sample, ("A", "B"), "continuous")


def _discrete_data(n_rows: int = 10) -> _MockData:
    """Return a small discrete two-node dataset."""
    rng = np.random.default_rng(1)
    sample = rng.integers(0, 3, size=(n_rows, 2)).astype(float)
    return _MockData(sample, ("X", "Y"), "categorical")


def _stdout_with_arcs(*arcs: tuple[str, str]) -> str:
    """Build mock R stdout with given directed arcs."""
    arc_lines = "".join(f"{f}\t{t}\n" for f, t in arcs)
    return f"---ARCS---\n{arc_lines}"


# ---------------------------------------------------------------------------
# _r_literal
# ---------------------------------------------------------------------------


# _r_literal quotes string values.
def test_r_literal_string() -> None:
    assert _r_literal("bic-g") == '"bic-g"'


# _r_literal returns TRUE for Python True.
def test_r_literal_true() -> None:
    assert _r_literal(True) == "TRUE"


# _r_literal returns FALSE for Python False.
def test_r_literal_false() -> None:
    assert _r_literal(False) == "FALSE"


# _r_literal returns Inf for positive infinity.
def test_r_literal_inf() -> None:
    assert _r_literal(float("inf")) == "Inf"


# _r_literal converts integers via repr.
def test_r_literal_int() -> None:
    assert _r_literal(10) == "10"


# _r_literal converts floats via repr.
def test_r_literal_float() -> None:
    assert _r_literal(0.5) == "0.5"


# ---------------------------------------------------------------------------
# _build_simple_call
# ---------------------------------------------------------------------------


# _build_simple_call produces a correct R assignment.
def test_build_simple_call_basic() -> None:
    call = _build_simple_call("hc", {"score": "bic-g"}, debug=False)
    assert call == 'graph <- hc(df, score = "bic-g")'


# _build_simple_call appends debug = TRUE when requested.
def test_build_simple_call_debug() -> None:
    call = _build_simple_call("hc", {}, debug=True)
    assert "debug = TRUE" in call


# _build_simple_call with no params uses only data varname.
def test_build_simple_call_no_params() -> None:
    call = _build_simple_call("pc.stable", {}, debug=False)
    assert call == "graph <- pc.stable(df)"


# ---------------------------------------------------------------------------
# _build_hybrid_call
# ---------------------------------------------------------------------------


# _build_hybrid_call splits score into maximize.args.
def test_build_hybrid_call_score_in_maximize_args() -> None:
    call = _build_hybrid_call(
        "h2pc",
        {"score": "bic-g", "alpha": 0.05, "test": "mi-g"},
        debug=False,
    )
    assert 'maximize.args = list(score = "bic-g")' in call
    assert 'restrict.args = list(alpha = 0.05, test = "mi-g")' in call


# _build_hybrid_call omits empty sub-arg lists.
def test_build_hybrid_call_no_restrict_args() -> None:
    call = _build_hybrid_call("mmhc", {"score": "bic-g"}, debug=False)
    assert "restrict.args" not in call
    assert "maximize.args" in call


# _build_hybrid_call appends debug = TRUE when requested.
def test_build_hybrid_call_debug() -> None:
    call = _build_hybrid_call("h2pc", {}, debug=True)
    assert "debug = TRUE" in call


# ---------------------------------------------------------------------------
# _build_r_script
# ---------------------------------------------------------------------------


# _build_r_script loads bnlearn without startup messages.
def test_build_r_script_suppresses_startup_messages() -> None:
    script = _build_r_script("df <- ...", "hc", {}, debug=False)
    assert "suppressPackageStartupMessages(library(bnlearn))" in script


# _build_r_script includes the data code.
def test_build_r_script_includes_data_code() -> None:
    script = _build_r_script("df <- data.frame()", "hc", {}, debug=False)
    assert "df <- data.frame()" in script


# _build_r_script prints the arcs sentinel.
def test_build_r_script_prints_sentinel() -> None:
    script = _build_r_script("", "hc", {}, debug=False)
    assert 'cat("---ARCS---\\n")' in script


# _build_r_script includes arc iteration code.
def test_build_r_script_includes_arc_loop() -> None:
    script = _build_r_script("", "hc", {}, debug=False)
    assert "arcs(graph)" in script
    assert 'sep = "\\t"' in script


# _build_r_script uses h2pc with hybrid call for h2pc algorithm.
def test_build_r_script_hybrid_algorithm() -> None:
    script = _build_r_script("", "h2pc", {"score": "bic-g"}, debug=False)
    assert "h2pc(" in script
    assert "maximize.args" in script


# ---------------------------------------------------------------------------
# BnlearnAdapter.convert_input
# ---------------------------------------------------------------------------


# convert_input returns dict with r_data_code key.
def test_convert_input_returns_r_data_code() -> None:
    adapter = BnlearnAdapter()
    data = _continuous_data()
    result = adapter.convert_input(data, None, None, None, None)
    assert "r_data_code" in result
    assert "read.csv" in result["r_data_code"]


# convert_input writes a datafile and records its path.
def test_convert_input_writes_data_file() -> None:
    adapter = BnlearnAdapter()
    data = _continuous_data()
    result = adapter.convert_input(data, None, None, None, None)
    assert Path(result["data_file"]).is_file()
    assert result["r_data_code"].startswith("df <- read.csv(")


# convert_input stores dstype from data object.
def test_convert_input_stores_dstype() -> None:
    adapter = BnlearnAdapter()
    data = _continuous_data()
    result = adapter.convert_input(data, None, None, None, None)
    assert result["dstype"] == "continuous"


# convert_input stores node names as list.
def test_convert_input_stores_nodes() -> None:
    adapter = BnlearnAdapter()
    data = _continuous_data()
    result = adapter.convert_input(data, None, None, None, None)
    assert result["nodes"] == ["A", "B"]


# convert_input respects the data process order and external names.
def test_convert_input_uses_process_order() -> None:
    adapter = BnlearnAdapter()
    rng = np.random.default_rng(3)
    sample = rng.standard_normal((5, 2))
    data = _MockData(sample, ("A", "B"), "continuous", order=(1, 0))
    result = adapter.convert_input(data, None, None, None, None)
    assert result["nodes"] == ["B", "A"]
    # Datafile columns follow the process order.
    assert _datafile_header(result["data_file"]) == "B,A"


# convert_input emits a datafile path R can read on any platform.
def test_convert_input_datafile_path_uses_forward_slashes() -> None:
    adapter = BnlearnAdapter()
    data = _continuous_data()
    result = adapter.convert_input(data, None, None, None, None)
    assert "\\" not in result["r_data_code"]


# convert_input keeps column names verbatim in R.
def test_convert_input_preserves_column_names() -> None:
    adapter = BnlearnAdapter()
    data = _continuous_data()
    result = adapter.convert_input(data, None, None, None, None)
    assert "check.names = FALSE" in result["r_data_code"]


# convert_input maps continuous columns to numeric R classes.
def test_convert_input_continuous_uses_numeric_col_classes() -> None:
    adapter = BnlearnAdapter()
    data = _continuous_data()
    result = adapter.convert_input(data, None, None, None, None)
    assert 'c("numeric", "numeric")' in result["r_data_code"]


# convert_input stores number of rows.
def test_convert_input_stores_n_rows() -> None:
    adapter = BnlearnAdapter()
    data = _continuous_data(n_rows=7)
    result = adapter.convert_input(data, None, None, None, None)
    assert result["n_rows"] == 7


# convert_input maps DISCRETE VariableType to factor colClasses.
def test_convert_input_discrete_variable_uses_factor() -> None:
    adapter = BnlearnAdapter()
    data = _discrete_data()
    vt = {
        "X": VariableType.DISCRETE,
        "Y": VariableType.DISCRETE,
    }
    result = adapter.convert_input(data, vt, None, None, None)
    assert 'c("factor", "factor")' in result["r_data_code"]


# convert_input maps BINARY VariableType to factor colClasses.
def test_convert_input_binary_variable_uses_factor() -> None:
    adapter = BnlearnAdapter()
    rng = np.random.default_rng(2)
    sample = rng.integers(0, 2, size=(5, 1)).astype(float)
    data = _MockData(sample, ("Z",), "categorical")
    vt = {"Z": VariableType.BINARY}
    result = adapter.convert_input(data, vt, None, None, None)
    assert 'c("factor")' in result["r_data_code"]


# convert_input recodes discrete states into sorted label order.
def test_convert_input_recodes_discrete_states_in_label_order() -> None:
    adapter = BnlearnAdapter()
    sample = np.array([[0], [1], [2]], dtype=np.uint8)
    categories = np.array([("z", "a", "m")], dtype=object)
    data = _MockData(
        sample,
        ("X",),
        "categorical",
        categories=categories,
    )
    vt = {"X": VariableType.DISCRETE}
    result = adapter.convert_input(data, vt, None, None, None)
    lines = Path(result["data_file"]).read_text(encoding="utf-8")
    assert lines.splitlines() == ["X", "2", "0", "1"]


# _sorted_rank_lookup pads codes only when there are over ten states.
def test_sorted_rank_lookup_pads_more_than_ten_states() -> None:
    categories = tuple(f"s{i:02d}" for i in range(11))
    lookup = _sorted_rank_lookup(tuple(reversed(categories)))
    assert list(lookup) == list(range(110, 99, -1))


# _column_code_lookup returns None for non-discrete columns.
def test_column_code_lookup_non_discrete_returns_none() -> None:
    data = _MockData(
        np.array([[0]], dtype=np.uint8),
        ("X",),
        "categorical",
        categories=np.array([("a", "b")], dtype=object),
    )
    assert _column_code_lookup(data, "X", {"X": "CONTINUOUS"}) is None


# _column_code_lookup returns None when categories are unavailable.
def test_column_code_lookup_missing_categories_returns_none() -> None:
    data = _MockData(np.array([[0]], dtype=np.uint8), ("X",), "categorical")
    assert _column_code_lookup(data, "X", {"X": "DISCRETE"}) is None


# _column_code_lookup returns None when the column is unknown.
def test_column_code_lookup_unknown_node_returns_none() -> None:
    data = _MockData(
        np.array([[0]], dtype=np.uint8),
        ("Z",),
        "categorical",
        categories=np.array([("a", "b")], dtype=object),
    )
    data.ext_to_orig = {"X": "Q"}
    assert _column_code_lookup(data, "X", {"X": "DISCRETE"}) is None


# _column_code_lookup returns None for single-state columns.
def test_column_code_lookup_single_state_returns_none() -> None:
    data = _MockData(
        np.array([[0]], dtype=np.uint8),
        ("X",),
        "categorical",
        categories=np.array([("a",)], dtype=object),
    )
    assert _column_code_lookup(data, "X", {"X": "DISCRETE"}) is None


# convert_input code size stays constant as the sample grows.
def test_convert_input_code_size_independent_of_rows() -> None:
    adapter = BnlearnAdapter()
    small = adapter.convert_input(
        _continuous_data(n_rows=10), None, None, None, None
    )
    large = adapter.convert_input(
        _continuous_data(n_rows=50000), None, None, None, None
    )
    assert len(large["r_data_code"]) == len(small["r_data_code"])
    assert len(large["r_data_code"]) < 500


# ---------------------------------------------------------------------------
# BnlearnAdapter.run
# ---------------------------------------------------------------------------


def _make_converted(
    dstype: str = "continuous", n_rows: int = 100
) -> dict[str, Any]:
    """Return a minimal convert_input result dict."""
    return {
        "r_data_code": "df <- data.frame(A = c(1.0), B = c(2.0))",
        "dstype": dstype,
        "nodes": ["A", "B"],
        "n_rows": n_rows,
    }


def _mock_run_r_script(sentinel_only: bool = True) -> str:
    """Return stub stdout with just the sentinel (no arcs)."""
    return "---ARCS---\n"


# run calls run_r_script exactly once.
def test_run_calls_run_r_script(mocker: Any) -> None:
    mock_rrs = mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        return_value="---ARCS---\n",
    )
    adapter = BnlearnAdapter()
    adapter.run(_make_converted(), "hc", {"score": "bic"}, trace=False)
    mock_rrs.assert_called_once()


# run appends -g suffix to bic score for continuous data.
def test_run_applies_gaussian_suffix_to_bic_for_continuous(
    mocker: Any,
) -> None:
    captured: dict[str, str] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    adapter = BnlearnAdapter()
    adapter.run(_make_converted("continuous"), "hc", {"score": "bic"})
    assert '"bic-g"' in captured["script"]


# run appends -g suffix to mi test for continuous data.
def test_run_applies_gaussian_suffix_to_mi_for_continuous(
    mocker: Any,
) -> None:
    captured: dict[str, str] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    adapter = BnlearnAdapter()
    adapter.run(
        _make_converted("continuous"),
        "pc-stable",
        {"test": "mi"},
    )
    assert '"mi-g"' in captured["script"]


# run does not append -g suffix for categorical data.
def test_run_no_gaussian_suffix_for_categorical(mocker: Any) -> None:
    captured: dict[str, str] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    adapter = BnlearnAdapter()
    adapter.run(
        _make_converted("categorical"),
        "hc",
        {"score": "bic"},
    )
    assert '"bic-g"' not in captured["script"]
    assert '"bic"' in captured["script"]


# run translates bdeu score to bde.
def test_run_translates_bdeu_to_bde(mocker: Any) -> None:
    captured: dict[str, str] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    adapter = BnlearnAdapter()
    adapter.run(
        _make_converted("categorical"),
        "hc",
        {"score": "bdeu"},
    )
    assert '"bde"' in captured["script"]
    assert "bdeu" not in captured["script"]


# run transforms k using 0.5 * k * log(N) for discrete bic.
def test_run_transforms_k_for_discrete_bic(mocker: Any) -> None:
    captured: dict[str, str] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    n_rows = 100
    k_in = 2.0
    expected_k = repr(0.5 * k_in * math.log(n_rows))
    adapter = BnlearnAdapter()
    adapter.run(
        _make_converted("categorical", n_rows=n_rows),
        "hc",
        {"score": "bic", "k": k_in},
    )
    assert expected_k in captured["script"]


# run does not transform k for bic-g (continuous bic).
def test_run_does_not_transform_k_for_bic_g(mocker: Any) -> None:
    captured: dict[str, str] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    adapter = BnlearnAdapter()
    adapter.run(
        _make_converted("continuous"),
        "hc",
        {"score": "bic", "k": 2.0},
    )
    # After Gaussian suffix adjustment score becomes bic-g, so k
    # transform does not apply.  k stays as 2.0.
    assert "k = 2.0" in captured["script"]


# run passes the timeout (seconds) through to run_r_script.
def test_run_passes_timeout_to_run_r_script(mocker: Any) -> None:
    captured: dict[str, Any] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        captured["timeout"] = timeout
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    adapter = BnlearnAdapter()
    adapter.run(
        _make_converted(),
        "hc",
        {"score": "bic"},
        timeout=3600,
    )
    assert captured["timeout"] == 3600


# run includes debug = TRUE in script when trace=True.
def test_run_includes_debug_when_trace(mocker: Any) -> None:
    captured: dict[str, str] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    adapter = BnlearnAdapter()
    adapter.run(_make_converted(), "hc", {}, trace=True)
    assert "debug = TRUE" in captured["script"]


# run does not include debug when trace=False.
def test_run_no_debug_when_trace_false(mocker: Any) -> None:
    captured: dict[str, str] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    adapter = BnlearnAdapter()
    adapter.run(_make_converted(), "hc", {}, trace=False)
    assert "debug = TRUE" not in captured["script"]


# run returns dict with stdout, algorithm and nodes.
def test_run_returns_correct_dict_structure(mocker: Any) -> None:
    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        return_value="---ARCS---\n",
    )
    adapter = BnlearnAdapter()
    result = adapter.run(_make_converted(), "hc", {})
    assert set(result.keys()) == {"stdout", "algorithm", "nodes"}
    assert result["algorithm"] == "hc"
    assert result["nodes"] == ["A", "B"]


# run deletes the temporary datafile once R has finished.
def test_run_deletes_data_file(mocker: Any) -> None:
    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        return_value="---ARCS---\n",
    )
    tmp = Path(tempfile.gettempdir()) / "causaliq_run_delete.csv"
    tmp.write_text("A\n1\n", encoding="utf-8")
    converted = _make_converted()
    converted["data_file"] = str(tmp)
    BnlearnAdapter().run(converted, "hc", {})
    assert not tmp.exists()


# run deletes the temporary datafile when R fails.
def test_run_deletes_data_file_on_error(mocker: Any) -> None:
    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=RRuntimeError("boom"),
    )
    tmp = Path(tempfile.gettempdir()) / "causaliq_run_error.csv"
    tmp.write_text("A\n1\n", encoding="utf-8")
    converted = _make_converted()
    converted["data_file"] = str(tmp)
    with pytest.raises(RRuntimeError):
        BnlearnAdapter().run(converted, "hc", {})
    assert not tmp.exists()


# run works when no datafile was written.
def test_run_without_data_file(mocker: Any) -> None:
    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        return_value="---ARCS---\n",
    )
    result = BnlearnAdapter().run(_make_converted(), "hc", {})
    assert result["algorithm"] == "hc"


# ---------------------------------------------------------------------------
# Score parameter filtering and R concurrency helpers
# ---------------------------------------------------------------------------


# filter_score_params drops unused iss for discrete bic.
def test_filter_score_params_drops_iss_for_bic() -> None:
    params = _filter_score_params({"score": "bic", "iss": 1.0, "k": 2.0})
    assert params == {"score": "bic", "k": 2.0}


# filter_score_params keeps iss and drops k for bde.
def test_filter_score_params_keeps_iss_for_bde() -> None:
    params = _filter_score_params({"score": "bde", "iss": 1.0, "k": 2.0})
    assert params == {"score": "bde", "iss": 1.0}


# filter_score_params leaves unknown scores unchanged.
def test_filter_score_params_unknown_score_unchanged() -> None:
    params = {"score": "custom", "iss": 1.0}
    assert _filter_score_params(params) == params


# run does not pass unused iss to bnlearn hc for discrete bic.
def test_run_filters_unused_iss_for_discrete_bic(mocker: Any) -> None:
    captured: dict[str, str] = {}

    def _capture(script: str, timeout: int | None = None) -> str:
        captured["script"] = script
        return "---ARCS---\n"

    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.run_r_script",
        side_effect=_capture,
    )
    adapter = BnlearnAdapter()
    adapter.run(
        _make_converted("categorical"),
        "hc",
        {"score": "bic", "iss": 1.0, "k": 2.0},
    )
    assert "iss =" not in captured["script"]
    assert "k =" in captured["script"]


# ---------------------------------------------------------------------------
# BnlearnAdapter.convert_output
# ---------------------------------------------------------------------------


def _raw_output(
    stdout: str,
    algorithm: str = "hc",
    nodes: list[str] | None = None,
) -> dict[str, Any]:
    """Build a minimal raw_output dict as returned by run."""
    return {
        "stdout": stdout,
        "algorithm": algorithm,
        "nodes": nodes if nodes is not None else ["A", "B"],
    }


# convert_output returns DAG for a score-based algorithm.
def test_convert_output_returns_dag_for_hc() -> None:
    from causaliq_core.graph import DAG

    adapter = BnlearnAdapter()
    raw = _raw_output(_stdout_with_arcs(("A", "B")))
    result = adapter.convert_output(raw)
    assert isinstance(result, DAG)


# convert_output returns PDAG for a constraint-based algorithm.
def test_convert_output_returns_pdag_for_pc_stable() -> None:
    from causaliq_core.graph import PDAG

    adapter = BnlearnAdapter()
    raw = _raw_output("---ARCS---\n", algorithm="pc-stable", nodes=["A", "B"])
    result = adapter.convert_output(raw)
    assert isinstance(result, PDAG)


# convert_output parses a directed arc correctly.
def test_convert_output_parses_directed_arc() -> None:
    adapter = BnlearnAdapter()
    raw = _raw_output(_stdout_with_arcs(("A", "B")))
    result = adapter.convert_output(raw)
    assert ("A", "B") in result.edges


# convert_output produces empty graph when no arcs present.
def test_convert_output_empty_graph() -> None:
    adapter = BnlearnAdapter()
    raw = _raw_output("---ARCS---\n")
    result = adapter.convert_output(raw)
    assert list(result.edges) == []


# convert_output collapses bidirectional arcs to undirected edges.
def test_convert_output_bidirectional_arcs_become_undirected() -> None:
    adapter = BnlearnAdapter()
    raw = _raw_output(
        _stdout_with_arcs(("A", "B"), ("B", "A")),
        algorithm="pc-stable",
    )
    result = adapter.convert_output(raw)
    # Should produce exactly one undirected edge.
    edges = result.edges
    assert len(edges) == 1
    from causaliq_core.graph import EdgeType

    assert list(edges.values())[0] == EdgeType.UNDIRECTED


# ---------------------------------------------------------------------------
# BnlearnAdapter.build_trace
# ---------------------------------------------------------------------------


# build_trace returns None for constraint-based algorithms.
def test_build_trace_returns_none_for_pc_stable() -> None:
    adapter = BnlearnAdapter()
    raw = _raw_output("---ARCS---\n", algorithm="pc-stable")
    assert adapter.build_trace(raw) is None


# build_trace returns None for gs.
def test_build_trace_returns_none_for_gs() -> None:
    adapter = BnlearnAdapter()
    raw = _raw_output("---ARCS---\n", algorithm="gs")
    assert adapter.build_trace(raw) is None


# build_trace returns None for iiamb.
def test_build_trace_returns_none_for_iiamb() -> None:
    adapter = BnlearnAdapter()
    raw = _raw_output("---ARCS---\n", algorithm="iiamb")
    assert adapter.build_trace(raw) is None


# build_trace returns list for hc algorithm.
def test_build_trace_returns_list_for_hc() -> None:
    adapter = BnlearnAdapter()
    raw = _raw_output("---ARCS---\n", algorithm="hc")
    result = adapter.build_trace(raw)
    assert isinstance(result, list)


# build_trace returns empty list when no debug output present.
def test_build_trace_empty_when_no_debug_output() -> None:
    adapter = BnlearnAdapter()
    raw = _raw_output("---ARCS---\n", algorithm="hc")
    result = adapter.build_trace(raw)
    assert result == []


# ---------------------------------------------------------------------------
# _parse_hc_trace
# ---------------------------------------------------------------------------

_SAMPLE_DEBUG = """\
* Running bnlearn algorithm hc ...
    score = bic-g
* current score: -1234.567890
    > delta between scores for nodes A B is 1.234567.
    @ adding A -> B.
    > delta between scores for nodes C D is 0.987654.
    @ removing C -> D.
* best operation was: adding A -> B.
* current score: -1233.333323
    > delta between scores for nodes E F is 0.543210.
    @ reversing E -> F.
* best operation was: reversing E -> F.
* current score: -1232.790113
"""


# _parse_hc_trace returns one step per best-operation line.
def test_parse_hc_trace_step_count() -> None:
    steps = _parse_hc_trace(_SAMPLE_DEBUG)
    assert len(steps) == 4
    assert steps[0]["arc_change"] is None
    assert steps[0]["operation"] == "init"
    assert steps[0]["alternative_operation"] is None
    assert steps[-1]["operation"] == "stop"
    assert steps[-1]["arc_change"] is None


# _parse_hc_trace parses adding operation as [from, to] list.
def test_parse_hc_trace_adding_uses_arrow_symbol() -> None:
    steps = _parse_hc_trace(_SAMPLE_DEBUG)
    assert steps[1]["arc_change"] == ["A", "B"]
    assert steps[1]["operation"] == "add"


# _parse_hc_trace parses removing operation as [from, to] list.
def test_parse_hc_trace_removing_uses_not_arrow_symbol() -> None:
    debug = """\
* current score: -10.0
    > delta between scores for nodes X Y is 2.0.
    @ removing X -> Y.
* best operation was: removing X -> Y.
"""
    steps = _parse_hc_trace(debug)
    assert steps[1]["arc_change"] == ["X", "Y"]
    assert steps[1]["operation"] == "delete"


# _parse_hc_trace parses reversing operation as [from, to] list.
def test_parse_hc_trace_reversing_uses_bidirectional_symbol() -> None:
    steps = _parse_hc_trace(_SAMPLE_DEBUG)
    assert steps[2]["arc_change"] == ["E", "F"]
    assert steps[2]["operation"] == "reverse"


# _parse_hc_trace records score delta for chosen operation.
def test_parse_hc_trace_records_score_increase() -> None:
    steps = _parse_hc_trace(_SAMPLE_DEBUG)
    assert steps[1]["score_increase"] == pytest.approx(1.234567)


# _parse_hc_trace preserves init and stop scores.
def test_parse_hc_trace_wraps_with_init_and_stop_scores() -> None:
    steps = _parse_hc_trace(_SAMPLE_DEBUG)
    assert steps[0]["score_increase"] == pytest.approx(-1234.56789)
    assert steps[-1]["score_increase"] == pytest.approx(-1232.790113)


# _parse_hc_trace sets time to None for all steps.
def test_parse_hc_trace_time_is_none() -> None:
    steps = _parse_hc_trace(_SAMPLE_DEBUG)
    assert all(s["time"] is None for s in steps)


# _parse_hc_trace returns empty list for empty debug text.
def test_parse_hc_trace_empty_input() -> None:
    assert _parse_hc_trace("") == []


# _parse_hc_trace ignores text without matching patterns.
def test_parse_hc_trace_ignores_non_matching_lines() -> None:
    steps = _parse_hc_trace("no matching lines here\n")
    assert steps == []


# ---------------------------------------------------------------------------
# translate_error
# ---------------------------------------------------------------------------


# translate_error maps non-unique-column R errors to input.
def test_translate_error_r_unique_columns_input() -> None:
    exc = RRuntimeError("columns X, Y do not have unique values")
    result = BnlearnAdapter().translate_error(exc)
    assert isinstance(result, LearningInputError)


# translate_error maps factor-level R errors to input.
def test_translate_error_r_factor_levels_input() -> None:
    exc = RRuntimeError("variable X is not a factor")
    result = BnlearnAdapter().translate_error(exc)
    assert isinstance(result, LearningInputError)


# translate_error maps R memory errors to memout via generic classifier.
def test_translate_error_r_memory_error() -> None:
    exc = RRuntimeError("cannot allocate vector of size 2.0 Gb")
    result = BnlearnAdapter().translate_error(exc)
    assert isinstance(result, LearningMemoryError)


# translate_error maps subprocess timeouts to timeout.
def test_translate_error_timeout() -> None:
    exc = subprocess.TimeoutExpired("Rscript", 60)
    result = BnlearnAdapter().translate_error(exc)
    assert isinstance(result, LearningTimeoutError)


# translate_error maps ValueError to input via generic classifier.
def test_translate_error_value_error_input() -> None:
    result = BnlearnAdapter().translate_error(ValueError("bad input"))
    assert isinstance(result, LearningInputError)


# translate_error maps generic R errors to internal.
def test_translate_error_generic_r_internal() -> None:
    exc = RRuntimeError("unknown R crash")
    result = BnlearnAdapter().translate_error(exc)
    assert isinstance(result, LearningInternalError)


# translate_error maps unknown exceptions to internal.
def test_translate_error_unknown_internal() -> None:
    result = BnlearnAdapter().translate_error(RuntimeError("boom"))
    assert isinstance(result, LearningInternalError)


# A failed datafile write removes the temporary file and re-raises.
def test_write_temp_datafile_removes_the_file_on_failure(
    mocker: Any,
) -> None:
    mocker.patch(
        "causaliq_discovery.algorithms.bnlearn.write_r_datafile",
        side_effect=OSError("boom"),
    )
    before = set(Path(tempfile.gettempdir()).glob("causaliq_*.csv"))

    with pytest.raises(OSError, match="boom"):
        _write_temp_datafile([[1]], ["x"])

    after = set(Path(tempfile.gettempdir()).glob("causaliq_*.csv"))
    assert after == before
