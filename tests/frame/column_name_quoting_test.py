from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import narwhals as nw
import narwhals.selectors as ncs
from tests.utils import Constructor, assert_equal_data

if TYPE_CHECKING:
    from collections.abc import Callable

# `c.d` must be read as one column, not as field `d` of struct `c`;
# `e`f` checks that a backtick inside a name is escaped.
DATA = {"a": [1, 2, 3], "c.d": [3, 1, 2], "e`f": [1, 1, 2]}


def frame(constructor: Constructor, data: dict[str, list[Any]]) -> Any:
    # Some backends can't be constructed with these names directly, so rename after.
    plain = {f"col_{i}": values for i, values in enumerate(data.values())}
    return nw.from_native(constructor(plain)).rename(dict(zip(plain, data, strict=True)))


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        (lambda df: df.select("c.d"), {"c.d": [3, 1, 2]}),
        (lambda df: df.select(nw.col("e`f")), {"e`f": [1, 1, 2]}),
        (lambda df: df.select(nw.nth(1)), {"c.d": [3, 1, 2]}),
        (lambda df: df.select(ncs.numeric()), DATA),
        (lambda df: df.with_columns(x=nw.col("c.d") + 1).select("x"), {"x": [4, 2, 3]}),
        (
            lambda df: df.filter(nw.col("c.d") > 1).sort("a"),
            {"a": [1, 3], "c.d": [3, 2], "e`f": [1, 2]},
        ),
        (lambda df: df.sort("c.d").select("a"), {"a": [2, 3, 1]}),
        (lambda df: df.top_k(1, by="c.d").select("a"), {"a": [1]}),
        (
            lambda df: df.group_by("e`f").agg(nw.col("c.d").sum()).sort("e`f"),
            {"e`f": [1, 2], "c.d": [4, 2]},
        ),
        (lambda df: df.unique(["e`f"], keep="none").select("a"), {"a": [3]}),
        (lambda df: df.rename({"c.d": "x"}).select("x"), {"x": [3, 1, 2]}),
        (
            lambda df: df.with_row_index("i", order_by="c.d").sort("a").select("i"),
            {"i": [2, 0, 1]},
        ),
        (
            lambda df: (
                df.with_columns(s=nw.col("a").sum().over("e`f")).sort("a").select("s")
            ),
            {"s": [3, 3, 3]},
        ),
    ],
)
def test_column_names_with_dots_and_backticks(
    constructor: Constructor,
    operation: Callable[[Any], Any],
    expected: dict[str, list[Any]],
) -> None:
    df = frame(constructor, DATA)
    assert_equal_data(operation(df), expected)


def test_join_with_dotted_column_names(constructor: Constructor) -> None:
    df = frame(constructor, DATA)
    other = frame(constructor, {"a": [1, 2], "c.d": [5, 6]})
    result = df.join(other, on="a").sort("a").select("c.d", "c.d_right")
    assert_equal_data(result, {"c.d": [3, 1], "c.d_right": [5, 6]})


def test_drop_nulls_with_dotted_column_name(constructor: Constructor) -> None:
    df = frame(constructor, {"a": [1, 2, 3], "c.d": [3, None, 2]})
    result = df.drop_nulls(subset=["c.d"]).sort("a").select("a")
    assert_equal_data(result, {"a": [1, 3]})


def test_join_on_dotted_key(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "sqlframe" in str(constructor):
        # SQLFrame's `join(on=...)` parses `c.d` as table `c`, column `d`.
        request.applymarker(pytest.mark.xfail)
    df = frame(constructor, {"c.d": [1, 2], "a": [3, 4]})
    other = frame(constructor, {"c.d": [1, 3], "b": [5, 6]})
    result = df.join(other, on="c.d").select("c.d", "a", "b")
    assert_equal_data(result, {"c.d": [1], "a": [3], "b": [5]})


def test_unpivot_dotted_column_names(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "sqlframe" in str(constructor):
        # SQLFrame writes the quoted name into the variable column.
        request.applymarker(pytest.mark.xfail)
    df = frame(constructor, {"k.j": [1, 2], "c.d": [3, 4]})
    result = df.unpivot(on=["c.d"], index=["k.j"]).sort("k.j")
    expected = {"k.j": [1, 2], "variable": ["c.d", "c.d"], "value": [3, 4]}
    assert_equal_data(result, expected)
