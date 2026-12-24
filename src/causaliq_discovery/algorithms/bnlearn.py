"""BnlearnAdapter: PackageAdapter wrapping bnlearn R algorithms."""

import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Union, cast

import numpy as np
import pandas as pd
from causaliq_core.graph import DAG, PDAG, SDG
from causaliq_core.r import r_arcs_to_edges, run_r_script, write_r_datafile
from causaliq_data import Data
from causaliq_data.numpy import NumPy

from causaliq_discovery.adapter import PackageAdapter
from causaliq_discovery.errors import LearningError, LearningInputError
from causaliq_discovery.variable_type import VariableType

# R variable name assigned to the data.frame.
_DATA_VARNAME = "df"

# Sentinel printed between debug output and arc table in stdout.
_ARCS_SENTINEL = "---ARCS---"

# Maps common algorithm names to bnlearn R function names.
_ALGO_R_NAME: dict[str, str] = {
    "hc": "hc",
    "tabu": "tabu",
    "pc-stable": "pc.stable",
    "gs": "gs",
    "iiamb": "inter.iamb",
    "h2pc": "h2pc",
    "mmhc": "mmhc",
}

# Score-based algorithms return DAGs; constraint-based return PDAGs.
_DAG_ALGORITHMS = frozenset({"hc", "tabu", "h2pc", "mmhc"})

# Hybrid algorithms split params into maximize.args / restrict.args.
_HYBRID_ALGORITHMS = frozenset({"h2pc", "mmhc"})

# Scores requiring the "-g" Gaussian suffix for continuous data.
_GAUSSIAN_SCORES = frozenset({"bic", "aic"})

# CI tests requiring the "-g" Gaussian suffix for continuous data.
_GAUSSIAN_TESTS = frozenset({"mi", "mi-sh"})

# Static mapping from common score value to bnlearn-specific value.
_SCORE_VALUE_MAP: dict[str, str] = {
    "bdeu": "bde",
}

# Score-specific parameters accepted by bnlearn for each score.
_SCORE_ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    "aic": frozenset({"k"}),
    "bic": frozenset({"k"}),
    "aic-g": frozenset({"k"}),
    "bic-g": frozenset({"k"}),
    "bde": frozenset({"iss", "prior"}),
    "bds": frozenset({"iss", "prior"}),
    "bdj": frozenset({"iss", "prior"}),
    "bge": frozenset({"prior"}),
    "k2": frozenset(),
    "loglik": frozenset(),
    "loglik-g": frozenset(),
}

# Hyperparameters that only apply to specific scores.
_SCORE_SPECIFIC_PARAMS = frozenset({"k", "iss", "prior"})


def _filter_score_params(params: dict[str, Any]) -> dict[str, Any]:
    """Remove score-specific parameters the score does not accept.

    Args:
        params: Hyperparameters using bnlearn score names.

    Returns:
        Parameters without score-specific arguments unused by the score.
    """
    score = str(params.get("score", ""))
    allowed = _SCORE_ALLOWED_PARAMS.get(score)
    if allowed is None:
        return params
    return {
        key: value
        for key, value in params.items()
        if key not in _SCORE_SPECIFIC_PARAMS or key in allowed
    }


# Map bnlearn action strings to common trace operation names.
_OPERATIONS: dict[str, str] = {
    "adding": "add",
    "removing": "delete",
    "reversing": "reverse",
}

# Params for the hill-climbing (maximise) phase of hybrid algorithms.
_MAXIMIZE_PARAMS = frozenset({"score", "k", "iss", "max.iter"})

# Params for the constraint (restrict) phase of hybrid algorithms.
_RESTRICT_PARAMS = frozenset({"alpha", "test"})

# Maps VariableType to the type string used by data_to_r_dataframe.
_VT_TO_R_TYPE: dict[VariableType, str] = {
    VariableType.CONTINUOUS: "CONTINUOUS",
    VariableType.DISCRETE: "DISCRETE",
    VariableType.BINARY: "DISCRETE",
    VariableType.ORDINAL: "DISCRETE",
    VariableType.COUNT: "CONTINUOUS",
}

# Message fragments that indicate ill-formed input in bnlearn/R.
_R_INPUT_PATTERNS = re.compile(
    r"unique|not a factor|must have at least|same length|"
    r"same number of rows|more than 50 levels",
    re.IGNORECASE,
)


class BnlearnAdapter(PackageAdapter):
    """PackageAdapter wrapping the bnlearn R package.

    Translates between the common causaliq-discovery interface and
    bnlearn's R API via the causaliq-core subprocess R session.
    Supports seven algorithms: hc, tabu, pc-stable, gs, iiamb,
    h2pc, and mmhc.
    """

    def convert_input(
        self,
        data: Union[pd.DataFrame, Data],
        variable_types: dict[str, VariableType] | None,
        sample_size: int | None,
        randomise: list | None,
        seed: int | None,
    ) -> dict[str, Any]:
        """Write the sample to a temporary CSV and build reading R code.

        The sample is written to a uniquely named CSV datafile and the
        returned ``r_data_code`` reads it back with ``read.csv``.
        Discrete columns with known category labels are read as integer
        codes and decoded to R factors using R's locale collation, while
        unlabelled categorical columns use R's factor reader and
        continuous columns become numeric vectors.  Handing the data over
        as a datafile keeps R's cost linear in the sample size:
        serialising values as R source code makes the R parser build one
        vector per value, which is orders of magnitude slower for large
        samples.  Normalisation and sampling are applied by
        ``learn_graph`` before this method is called.

        The caller owns the datafile; :meth:`run` deletes it once the
        R script has finished.

        Args:
            data: Input data as a CausalIQ NumPy Data object.
            variable_types: Resolved variable types, or None if all
                variables are assumed continuous.
            sample_size: Already applied by learn_graph; ignored.
            randomise: Already applied by learn_graph; ignored.
            seed: Already applied by learn_graph; ignored.

        Returns:
            Dict with keys:
            ``r_data_code``: R source that reads the datafile into
            ``df``.
            ``data_file``: Full path of the temporary CSV datafile.
            ``dstype``: Dataset type, ``"continuous"`` or
            ``"categorical"``.
            ``nodes``: Ordered list of node names.
            ``n_rows``: Number of rows in the dataset.
        """
        data = cast(NumPy, data)
        vt: dict[str, VariableType] = variable_types or {}
        columns = list(data.get_order())
        ordered_sample = data.sample[:, list(data.order)]
        node_types: dict[str, str] = {
            col: _VT_TO_R_TYPE.get(
                vt.get(data.ext_to_orig[col], VariableType.CONTINUOUS),
                "CONTINUOUS",
            )
            for col in columns
        }
        labels = _discrete_column_labels(
            data, columns, node_types, ordered_sample
        )
        data_file = _write_temp_datafile(ordered_sample, columns)
        r_data_code = _build_data_code(data_file, columns, node_types, labels)
        return {
            "r_data_code": r_data_code,
            "data_file": data_file,
            "dstype": data.dstype,
            "nodes": columns,
            "n_rows": data.N,
        }

    def run(
        self,
        converted_data: dict[str, Any],
        algorithm: str,
        mapped_hyperparameters: dict[str, Any],
        trace: bool = False,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """Build and execute the bnlearn R script.

        Adjusts score and CI-test names for Gaussian continuous data,
        applies the BIC penalty-weight transformation for discrete
        data, then calls ``run_r_script`` with the assembled R code.
        When ``timeout`` is given, the R subprocess is limited to that
        many seconds and raises ``subprocess.TimeoutExpired`` on expiry
        (classified as the ``timeout`` status by ``translate_error``).

        When ``trace=True``, bnlearn's ``debug=TRUE`` output is
        captured in stdout before the arcs sentinel, allowing
        ``build_trace`` to parse the score steps.

        The temporary datafile created by ``convert_input`` is deleted
        once the R script has finished, whether it succeeded or not.

        Args:
            converted_data: Dict returned by convert_input.
            algorithm: Common algorithm name, e.g. ``"hc"``.
            mapped_hyperparameters: Hyperparameters with names
                already translated via
                ``AlgorithmSpec.hyperparameter_name_map``.
            trace: If True, enable bnlearn debug output.
            timeout: Maximum allowed execution time in seconds, or
                None to use the R session default.

        Returns:
            Dict with keys:
            ``stdout``: Raw stdout captured from R.
            ``algorithm``: The common algorithm name.
            ``nodes``: Ordered node names from convert_input.

        Raises:
            RNotAvailableError: If R is not installed or not on PATH.
            RRuntimeError: If the R script raises a runtime error.
            subprocess.TimeoutExpired: If the script exceeds
                ``timeout`` seconds.
        """
        dstype = converted_data["dstype"]
        nodes = converted_data["nodes"]
        n_rows = converted_data["n_rows"]
        r_data_code = converted_data["r_data_code"]

        params: dict[str, Any] = {
            k: v
            for k, v in mapped_hyperparameters.items()
            if not (k == "max.tabu" and v == 0)
        }

        # Apply static score value translation (e.g. bdeu → bde).
        if "score" in params:
            params["score"] = _SCORE_VALUE_MAP.get(
                params["score"], params["score"]
            )

        # Append "-g" Gaussian suffix for continuous data.
        if dstype == "continuous":
            if "score" in params and params["score"] in _GAUSSIAN_SCORES:
                params["score"] = params["score"] + "-g"
            if "test" in params and params["test"] in _GAUSSIAN_TESTS:
                params["test"] = params["test"] + "-g"

        # Remove score-specific arguments that the selected score does not
        # accept (for example iss is unused by bic).
        params = _filter_score_params(params)

        # Transform k for discrete BIC: bnlearn uses an absolute
        # penalty; the common penalty_weight is a relative multiplier
        # where 1.0 = standard BIC penalty = log(N) / 2.
        if "k" in params and params.get("score") == "bic" and n_rows > 0:
            params["k"] = 0.5 * params["k"] * math.log(n_rows)

        script = _build_r_script(
            r_data_code=r_data_code,
            algorithm=algorithm,
            params=params,
            debug=trace,
        )
        data_file: str | None = converted_data.get("data_file")
        try:
            stdout = run_r_script(script, timeout=timeout or 60)
        finally:
            _remove_datafile(data_file)
        return {
            "stdout": stdout,
            "algorithm": algorithm,
            "nodes": nodes,
        }

    def convert_output(self, raw_output: dict[str, Any]) -> SDG:
        """Parse arcs from R stdout and return an SDG.

        Splits stdout on the arcs sentinel to isolate the arc table,
        then uses ``r_arcs_to_edges`` to collapse bidirectional pairs
        (which bnlearn uses for undirected edges) into single
        undirected edge tuples.

        Args:
            raw_output: Dict returned by run.

        Returns:
            DAG for score-based algorithms (hc, tabu, h2pc, mmhc);
            PDAG for constraint-based algorithms (pc-stable, gs,
            iiamb).
        """
        stdout: str = raw_output["stdout"]
        algorithm: str = raw_output["algorithm"]
        nodes: list[str] = raw_output["nodes"]

        parts = stdout.split(_ARCS_SENTINEL + "\n", 1)
        arcs_text = parts[1] if len(parts) > 1 else ""

        arc_pairs: list[tuple[str, str]] = []
        for line in arcs_text.splitlines():
            line = line.strip()
            if "\t" in line:
                from_node, to_node = line.split("\t", 1)
                arc_pairs.append((from_node.strip(), to_node.strip()))

        edges = r_arcs_to_edges(arc_pairs)

        if algorithm in _DAG_ALGORITHMS:
            return DAG(nodes, edges)
        return PDAG(nodes, edges)

    def build_trace(
        self, raw_output: dict[str, Any]
    ) -> list[dict[str, Any]] | None:
        """Parse bnlearn debug output into score_steps format.

        Extracts arc changes and score deltas from the verbose
        ``debug=TRUE`` output produced by HC-family algorithms.
        Constraint-based algorithms (pc-stable, gs, iiamb) produce
        no parseable trace and return ``None``.

        Args:
            raw_output: Dict returned by run.

        Returns:
            List of score_step dicts for score-based algorithms,
            or ``None`` for constraint-based algorithms.  Each dict
            contains:
            ``time``: ``None`` — bnlearn provides no per-step timing.
            ``arc_change``: Arc changed as ``[from, to]`` list.
            ``score_increase``: Score delta for the chosen change.
        """
        algorithm: str = raw_output["algorithm"]
        if algorithm not in _DAG_ALGORITHMS:
            return None

        stdout: str = raw_output["stdout"]
        sentinel_pos = stdout.find(_ARCS_SENTINEL)
        debug_text = stdout[:sentinel_pos] if sentinel_pos >= 0 else stdout
        return _parse_hc_trace(debug_text)

    def translate_error(self, exc: Exception) -> LearningError:
        """Translate bnlearn/R exceptions into LearningError subtypes.

        Recognises bnlearn-specific messages that indicate ill-formed
        input (e.g. columns without unique values or factor levels)
        and falls back to the generic classifier for everything else.

        Args:
            exc: Exception raised by the bnlearn R integration.

        Returns:
            A LearningError instance whose ``status`` attribute
            carries the failure category.
        """
        message = str(exc) or type(exc).__name__
        if _R_INPUT_PATTERNS.search(message):
            return LearningInputError(message)
        return super().translate_error(exc)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


_FACTOR_DECODER = (
    ".decode_factor <- function(codes, labels) {\n"
    "    codes <- as.integer(codes)\n"
    "    used <- sort(unique(codes[!is.na(codes)]))\n"
    "    labs <- labels[used + 1L]\n"
    "    ord <- order(labs)\n"
    "    rank <- integer(length(labels))\n"
    "    rank[used + 1L] <- match(seq_along(used), ord)\n"
    "    factor(rank[codes + 1L], levels = seq_along(ord), "
    "labels = labs[ord])\n"
    "}"
)


def _discrete_column_labels(
    data: Any,
    columns: list[str],
    node_types: dict[str, str],
    sample: Any,
) -> dict[str, tuple[str, ...]]:
    """Return labels for discrete columns read as integer codes.

    Labels are passed to R so factor levels can be sorted with R's
    locale collation, matching legacy
    ``read.csv(colClasses = "factor")`` level ordering.  Non-integer
    samples fall back to R factor parsing, which preserves the
    behaviour of mixed continuous/categorical inputs.

    Args:
        data: CausalIQ data object holding the categories.
        columns: Column names in sample order.
        node_types: R node type per column.
        sample: Sample array written to the temporary CSV.

    Returns:
        Mapping from column name to labels in code order.
    """
    if not np.issubdtype(sample.dtype, np.integer):
        return {}
    labels: dict[str, tuple[str, ...]] = {}
    for column in columns:
        values = _column_labels(data, column, node_types)
        if values is not None:
            labels[column] = values
    return labels


def _column_labels(
    data: Any,
    column: str,
    node_types: dict[str, str],
) -> tuple[str, ...] | None:
    """Return category labels for a discrete column, if available.

    Args:
        data: CausalIQ data object holding the categories.
        column: External column name.
        node_types: R node type per column.

    Returns:
        Labels in the data object's code order, or None when the column
        is not discrete or has no category labels.
    """
    if node_types.get(column) != "DISCRETE":
        return None
    categories = getattr(data, "categories", None)
    if categories is None:
        return None
    orig = getattr(data, "ext_to_orig", {}).get(column, column)
    nodes = getattr(data, "nodes", ())
    if orig not in nodes:
        return None
    cats = categories[nodes.index(orig)]
    if cats is None:
        return None
    return tuple(str(value) for value in cats)


def _r_character_literal(value: str) -> str:
    """Return an escaped R string literal.

    Args:
        value: Python string to quote.

    Returns:
        Double-quoted R string literal.
    """
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _r_path_literal(path: str) -> str:
    """Return an R string literal for a filesystem path.

    Args:
        path: Filesystem path.

    Returns:
        Double-quoted R string literal with forward slashes.
    """
    return _r_character_literal(path.replace("\\", "/"))


def _r_character_vector(values: tuple[str, ...]) -> str:
    """Return an R character vector literal.

    Args:
        values: Strings to place in the vector.

    Returns:
        R ``c(...)`` expression.
    """
    items = ", ".join(_r_character_literal(value) for value in values)
    return f"c({items})"


def _r_col_classes(
    columns: list[str],
    node_types: dict[str, str],
    labels: dict[str, tuple[str, ...]],
) -> str:
    """Return R colClasses for integer and continuous columns.

    Args:
        columns: Column names in file order.
        node_types: R node type per column.
        labels: Columns with labels that will be decoded to factors in R.

    Returns:
        R vector expression, e.g. ``c("integer", "numeric")``.
    """
    classes: list[str] = []
    for column in columns:
        if column in labels:
            classes.append('"integer"')
        elif node_types.get(column) == "DISCRETE":
            classes.append('"factor"')
        else:
            classes.append('"numeric"')
    return "c(" + ", ".join(classes) + ")"


def _build_data_code(
    path: str,
    columns: list[str],
    node_types: dict[str, str],
    labels: dict[str, tuple[str, ...]],
) -> str:
    """Return R code reading the datafile and decoding factors in R.

    Discrete columns with known labels are read as integer codes and
    converted to factors in R using R's locale collation, matching the
    legacy label input.  Columns without labels keep R's factor reader.

    Args:
        path: Full path of the temporary CSV datafile.
        columns: Column names in file order.
        node_types: R node type per column.
        labels: Category labels for integer-coded discrete columns.

    Returns:
        R source code assigning the data.frame to ``df``.
    """
    classes = _r_col_classes(columns, node_types, labels)
    read_line = (
        f"{_DATA_VARNAME} <- read.csv({_r_path_literal(path)}, "
        f"colClasses = {classes}, check.names = FALSE)"
    )
    lines = [read_line]
    if not labels:
        return read_line
    lines.append(_FACTOR_DECODER)
    for column, values in labels.items():
        col_lit = _r_character_literal(column)
        vec = _r_character_vector(values)
        lines.append(
            f"{_DATA_VARNAME}[[{col_lit}]] <- "
            f".decode_factor({_DATA_VARNAME}[[{col_lit}]], {vec})"
        )
    return "\n".join(lines)


def _write_temp_datafile(sample: Any, columns: list[str]) -> str:
    """Write the sample to a uniquely named temporary CSV datafile.

    Args:
        sample: Ordered sample as a 2-D NumPy array, shape
            (n_rows, n_columns).
        columns: Column names in sample order.

    Returns:
        Full path of the temporary CSV file.

    Raises:
        OSError: If the file cannot be created or written.
    """
    handle, path = tempfile.mkstemp(prefix="causaliq_", suffix=".csv")
    os.close(handle)
    try:
        write_r_datafile(sample, columns, path)
    except Exception:
        _remove_datafile(path)
        raise
    return path


def _remove_datafile(path: str | None) -> None:
    """Delete a temporary datafile, ignoring a missing file.

    Args:
        path: Full path of the datafile, or None when no datafile was
            written.
    """
    if path is None:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:  # pragma: no cover - file lock race on Windows
        pass


def _r_literal(value: Any) -> str:
    """Convert a Python value to its R literal representation.

    Args:
        value: Python value to convert.

    Returns:
        R literal string, e.g. ``'"bic-g"'``, ``'10'``, ``'TRUE'``,
        or ``'Inf'``.
    """
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, float) and math.isinf(value) and value > 0:
        return "Inf"
    return repr(value)


def _build_simple_call(
    r_func: str,
    params: dict[str, Any],
    debug: bool,
) -> str:
    """Build a simple bnlearn algorithm call as an R statement.

    Args:
        r_func: R function name, e.g. ``"hc"``.
        params: Hyperparameters to pass (bnlearn names, no debug).
        debug: If True, append ``debug = TRUE``.

    Returns:
        R source line assigning the learnt graph to ``graph``.
    """
    args = [_DATA_VARNAME]
    for k, v in params.items():
        args.append(f"{k} = {_r_literal(v)}")
    if debug:
        args.append("debug = TRUE")
    return f"graph <- {r_func}({', '.join(args)})"


def _build_hybrid_call(
    r_func: str,
    params: dict[str, Any],
    debug: bool,
) -> str:
    """Build an h2pc/mmhc call splitting params into sub-arg lists.

    Parameters named in ``_MAXIMIZE_PARAMS`` go into
    ``maximize.args``; those in ``_RESTRICT_PARAMS`` go into
    ``restrict.args``.

    Args:
        r_func: R function name, e.g. ``"h2pc"``.
        params: All hyperparameters (bnlearn names, no debug).
        debug: If True, append ``debug = TRUE``.

    Returns:
        R source line assigning the learnt graph to ``graph``.
    """
    max_args = {k: v for k, v in params.items() if k in _MAXIMIZE_PARAMS}
    res_args = {k: v for k, v in params.items() if k in _RESTRICT_PARAMS}

    call_args = [_DATA_VARNAME]
    if max_args:
        inner = ", ".join(
            f"{k} = {_r_literal(v)}" for k, v in max_args.items()
        )
        call_args.append(f"maximize.args = list({inner})")
    if res_args:
        inner = ", ".join(
            f"{k} = {_r_literal(v)}" for k, v in res_args.items()
        )
        call_args.append(f"restrict.args = list({inner})")
    if debug:
        call_args.append("debug = TRUE")
    return f"graph <- {r_func}({', '.join(call_args)})"


def _build_r_script(
    r_data_code: str,
    algorithm: str,
    params: dict[str, Any],
    debug: bool,
) -> str:
    """Assemble a complete bnlearn R script.

    Generates R code that:

    1. Loads bnlearn (suppressing startup messages).
    2. Creates the data.frame from ``r_data_code``.
    3. Runs the algorithm.
    4. Prints the arcs sentinel then one tab-separated arc per line.

    Args:
        r_data_code: R source that assigns the data.frame to ``df``.
        algorithm: Common algorithm name.
        params: Hyperparameters with bnlearn-specific names.
        debug: If True, enable bnlearn debug output in the call.

    Returns:
        Complete R script as a single string.
    """
    r_func = _ALGO_R_NAME[algorithm]

    if algorithm in _HYBRID_ALGORITHMS:
        algo_call = _build_hybrid_call(r_func, params, debug)
    else:
        algo_call = _build_simple_call(r_func, params, debug)

    arc_output = (
        "a <- arcs(graph)\n"
        "for (i in seq_len(nrow(a))) {\n"
        '    cat(a[i, "from"], a[i, "to"], sep = "\\t")\n'
        '    cat("\\n")\n'
        "}"
    )
    lines = [
        "suppressPackageStartupMessages(library(bnlearn))",
        r_data_code,
        algo_call,
        f'cat("{_ARCS_SENTINEL}\\n")',
        arc_output,
    ]
    return "\n".join(lines) + "\n"


def _parse_hc_trace(debug_text: str) -> list[dict[str, Any]]:
    """Parse bnlearn HC debug output into a score_steps list.

    Extracts arc changes and their score deltas from the verbose
    output produced when ``debug=TRUE`` is passed to ``hc()`` or
    ``tabu()``.  Each completed iteration produces one step dict,
    wrapped with synthetic ``init`` and ``stop`` records built from
    bnlearn's current-score lines.

    Args:
        debug_text: Stdout captured before the arcs sentinel.

    Returns:
        List of step dicts, each with keys:
        ``time``: Always ``None`` — bnlearn has no per-step timing.
        ``arc_change``: Arc-change as ``[from, to]`` list.
        ``score_increase``: Score delta for the chosen operation.
    """
    best_pat = re.compile(
        r"^\* best operation was: "
        r"(adding|removing|reversing)\s+(\S+)\s+->\s+(\S+)\s*\.$"
    )
    current_pat = re.compile(
        r"^\* current score: " r"([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s*$"
    )
    delta_pat = re.compile(
        r"^\s+> delta between scores for nodes (\S+) (\S+) is "
        r"([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\.$"
    )
    poss_pat = re.compile(
        r"^\s+@ (adding|removing|reversing) (\S+) -> (\S+)\s*\.$"
    )

    steps: list[dict[str, Any]] = []
    deltas: dict[tuple[str, str, str], float] = {}
    last_delta: tuple[str, str, float] | None = None
    current_scores: list[float] = []

    for line in debug_text.splitlines():
        current_m = current_pat.match(line)
        if current_m:
            current_scores.append(float(current_m.group(1)))
            continue

        delta_m = delta_pat.match(line)
        if delta_m:
            last_delta = (
                delta_m.group(1),
                delta_m.group(2),
                float(delta_m.group(3)),
            )
            continue

        poss_m = poss_pat.match(line)
        if poss_m is not None and last_delta is not None:
            action = poss_m.group(1)
            n1, n2 = poss_m.group(2), poss_m.group(3)
            deltas[(action, n1, n2)] = last_delta[2]
            last_delta = None
            continue

        best_m = best_pat.match(line)
        if best_m:
            action = best_m.group(1)
            n1, n2 = best_m.group(2), best_m.group(3)
            delta = deltas.get((action, n1, n2), 0.0)
            steps.append(
                {
                    "time": None,
                    "arc_change": [n1, n2],
                    "operation": _OPERATIONS.get(action, action),
                    "alternative_operation": None,
                    "score_increase": round(delta, 6),
                }
            )
            deltas = {}
            last_delta = None

    if not current_scores:
        return steps

    return [
        {
            "time": None,
            "arc_change": None,
            "operation": "init",
            "alternative_operation": None,
            "score_increase": round(current_scores[0], 6),
        },
        *steps,
        {
            "time": None,
            "arc_change": None,
            "operation": "stop",
            "alternative_operation": None,
            "score_increase": round(current_scores[-1], 6),
        },
    ]
