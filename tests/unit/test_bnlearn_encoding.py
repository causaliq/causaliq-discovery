"""Unit tests for bnlearn R encoding helpers."""

from types import SimpleNamespace

import numpy as np

from causaliq_discovery.algorithms.bnlearn import (
    _build_data_code,
    _column_labels,
    _discrete_column_labels,
    _r_character_literal,
    _r_character_vector,
    _r_col_classes,
    _r_path_literal,
)


# _column_labels converts category values to strings.
def test_column_labels_returns_string_tuple() -> None:
    data = SimpleNamespace(
        nodes=("X",),
        categories=[(1, "a")],
        ext_to_orig={"X": "X"},
    )
    assert _column_labels(data, "X", {"X": "DISCRETE"}) == ("1", "a")


# _column_labels returns None for a non-discrete column.
def test_column_labels_non_discrete_returns_none() -> None:
    data = SimpleNamespace(
        nodes=("X",),
        categories=[("a", "b")],
        ext_to_orig={"X": "X"},
    )
    assert _column_labels(data, "X", {"X": "CONTINUOUS"}) is None


# _column_labels returns None when categories are unavailable.
def test_column_labels_missing_categories_returns_none() -> None:
    data = SimpleNamespace(nodes=("X",), ext_to_orig={"X": "X"})
    assert _column_labels(data, "X", {"X": "DISCRETE"}) is None


# _column_labels returns None when the original node is unknown.
def test_column_labels_unknown_node_returns_none() -> None:
    data = SimpleNamespace(
        nodes=("Z",),
        categories=[("a", "b")],
        ext_to_orig={"X": "Q"},
    )
    assert _column_labels(data, "X", {"X": "DISCRETE"}) is None


# _column_labels returns None when a column has no label tuple.
def test_column_labels_none_categories_returns_none() -> None:
    data = SimpleNamespace(
        nodes=("X",),
        categories=[None],
        ext_to_orig={"X": "X"},
    )
    assert _column_labels(data, "X", {"X": "DISCRETE"}) is None


# _discrete_column_labels returns empty labels for float samples.
def test_discrete_column_labels_float_sample_returns_empty() -> None:
    data = SimpleNamespace(
        nodes=("X",),
        categories=[("a", "b")],
        ext_to_orig={"X": "X"},
    )
    sample = np.array([[0.0], [1.0]])
    result = _discrete_column_labels(data, ["X"], {"X": "DISCRETE"}, sample)
    assert result == {}


# _discrete_column_labels keeps labelled columns and skips unlabelled ones.
def test_discrete_column_labels_filters_labelled_columns() -> None:
    data = SimpleNamespace(
        nodes=("X", "Y"),
        categories=[("a", "b"), None],
        ext_to_orig={"X": "X", "Y": "Y"},
    )
    sample = np.array([[0, 0], [1, 0]], dtype=np.uint8)
    node_types = {"X": "DISCRETE", "Y": "DISCRETE"}
    assert _discrete_column_labels(data, ["X", "Y"], node_types, sample) == {
        "X": ("a", "b")
    }


# _r_character_literal escapes special characters.
def test_r_character_literal_escapes_special_characters() -> None:
    value = 'a\\b"c\nd\re\tf'
    expected = '"a\\\\b\\"c\\nd\\re\\tf"'
    assert _r_character_literal(value) == expected


# _r_path_literal converts Windows separators to forward slashes.
def test_r_path_literal_uses_forward_slashes() -> None:
    assert _r_path_literal("C:\\tmp\\a.csv") == '"C:/tmp/a.csv"'


# _r_character_vector renders an R c() expression.
def test_r_character_vector_joins_strings() -> None:
    assert _r_character_vector(("a", "b")) == 'c("a", "b")'


# _r_col_classes chooses integer, factor and numeric classes.
def test_r_col_classes_mixed_columns() -> None:
    columns = ["A", "B", "C"]
    node_types = {"A": "DISCRETE", "B": "DISCRETE", "C": "CONTINUOUS"}
    labels = {"A": ("a", "b")}
    assert _r_col_classes(columns, node_types, labels) == (
        'c("integer", "factor", "numeric")'
    )


# _build_data_code returns only the read line without discrete labels.
def test_build_data_code_without_labels() -> None:
    code = _build_data_code(
        "C:\\tmp\\a.csv",
        ["A"],
        {"A": "CONTINUOUS"},
        {},
    )
    assert code == (
        'df <- read.csv("C:/tmp/a.csv", colClasses = c("numeric"), '
        "check.names = FALSE)"
    )


# _build_data_code appends an R factor decoder for labelled columns.
def test_build_data_code_with_labels_uses_r_decoder() -> None:
    code = _build_data_code(
        "C:\\tmp\\a.csv",
        ["X"],
        {"X": "DISCRETE"},
        {"X": ("z", "a")},
    )
    assert ".decode_factor <- function(codes, labels)" in code
    assert 'df[["X"]] <- .decode_factor(df[["X"]], c("z", "a"))' in code
    assert 'colClasses = c("integer")' in code
