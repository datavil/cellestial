"""`volcano`, `volcanos` and `markers` of a table of results instead of a data object."""

import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest
import scanpy as sc
from polars.testing import assert_frame_equal

import cellestial as cl
from cellestial.errors import (
    CellestialWarning,
    EmptySelectionError,
    InvalidArgumentError,
    InvalidArgumentTypeError,
    KeyNotFoundError,
    UnsupportedDataTypeError,
)

GROUP = "cell_type_lvl1"


@pytest.fixture
def table():
    """The table of issue 90, with a second group."""
    return pl.DataFrame(
        {
            "group": ["a", "a", "b"],
            "name": ["G1", "G2", "G1"],
            "statistic": [5.1, -3.2, 1.0],
            "log_fold_change": [2.0, -1.5, 0.3],
            "p_value": [1e-6, 1e-3, 0.2],
            "adjusted_p_value": [2e-6, 1e-3, 0.3],
        }
    )


@pytest.fixture
def comparison():
    """One comparison with the columns of PyDESeq2, in gene order, with its missing p-values."""
    return pl.DataFrame(
        {
            "gene": ["G1", "G2", "G3", "G4", "G5"],
            "baseMean": [10.0, 200.0, 50.0, 0.0, 3.0],
            "log2FoldChange": [0.2, 3.0, -2.0, None, 4.0],
            "stat": [0.4, 9.0, -6.0, None, 2.0],
            "pvalue": [0.6, 1e-12, 1e-7, None, 0.04],
            "padj": [0.7, 1e-10, 1e-6, None, None],
        }
    )


PYDESEQ2 = {
    "variable_column": "gene",
    "logfoldchange_column": "log2FoldChange",
    "pvalue_column": "padj",
}


@pytest.fixture(scope="module")
def ranked(adata):
    """A real ranking, stored in a data object."""
    source = adata.copy()
    source.uns = {}
    source.raw = None
    sc.tl.rank_genes_groups(source, GROUP, method="t-test")
    return source


@pytest.fixture(scope="module")
def ranked_table(ranked):
    """The numbers of `ranked` as a table with the column names of cytoplex."""
    record = ranked.uns["rank_genes_groups"]
    fields = {
        "name": "names",
        "statistic": "scores",
        "log_fold_change": "logfoldchanges",
        "p_value": "pvals",
        "adjusted_p_value": "pvals_adj",
    }
    return pl.concat(
        pl.DataFrame({column: record[field][group] for column, field in fields.items()})
        .with_columns(pl.lit(group).alias("group"))
        .with_columns(pl.col("statistic", "log_fold_change").cast(pl.Float64))
        for group in record["names"].dtype.names
    )


def _plotted_frames(plot) -> list[pl.DataFrame]:
    """Return the data of a plot, or of each panel of a grid."""
    figures = getattr(plot, "figures", None) or [plot]
    # A grid fills its last row with blank cells.
    return [cl.retrieve(figure) for figure in figures if figure is not None]


def _assert_same_data(plot, expected, renamed: dict[str, str]) -> None:
    frames, expected_frames = _plotted_frames(plot), _plotted_frames(expected)
    assert len(frames) == len(expected_frames)
    for frame, expected_frame in zip(frames, expected_frames, strict=True):
        assert_frame_equal(frame.rename(renamed), expected_frame)


VOLCANO_NAMES = {"name": "variable", "log_fold_change": "logfoldchange"}


# ---- the same numbers give the same plot ----


@pytest.mark.parametrize("use_adjusted_pvalue", [True, False])
def test_volcano_of_a_table_equals_the_data_object(ranked, ranked_table, use_adjusted_pvalue):
    options = {"use_adjusted_pvalue": use_adjusted_pvalue}
    pvalues = {"adjusted_p_value": "pvalue_adj"} if use_adjusted_pvalue else {"p_value": "pvalue"}
    plot = cl.volcano(ranked_table, "Monocytes", **options)
    expected = cl.volcano(ranked, "Monocytes", **options)
    assert cl.retrieve(plot).height > 100
    _assert_same_data(plot, expected, VOLCANO_NAMES | pvalues)


def test_volcanos_of_a_table_equal_the_data_object(ranked, ranked_table):
    groups = ["B Cells", "Monocytes"]
    _assert_same_data(
        cl.volcanos(ranked_table, groups),
        cl.volcanos(ranked, groups),
        VOLCANO_NAMES | {"adjusted_p_value": "pvalue_adj"},
    )


@pytest.mark.parametrize("groups", [None, ["Monocytes", "B Cells"]])
def test_markers_of_a_table_equal_the_data_object(ranked, ranked_table, groups):
    plot = cl.markers(ranked_table, groups=groups)
    expected = cl.markers(ranked, groups=groups)
    _assert_same_data(plot, expected, {"name": "variable", "statistic": "score"})


def test_markers_do_not_depend_on_the_order_of_rows(ranked_table):
    groups = ["Monocytes", "B Cells"]
    shuffled = ranked_table.sample(fraction=1.0, shuffle=True, seed=1)
    _assert_same_data(
        cl.markers(shuffled, groups=groups), cl.markers(ranked_table, groups=groups), {}
    )


# ---- tables of other tools ----


def test_example_of_the_issue(table):
    volcano = cl.volcano(table, "a")
    assert cl.retrieve(volcano)["significance"].to_list() == ["up", "down"]
    markers = _plotted_frames(cl.markers(table))
    assert [frame["name"].to_list() for frame in markers] == [["G1", "G2"], ["G1"]]
    volcano.to_svg()
    cl.markers(table).to_svg()


def test_group_can_be_left_out_of_one_comparison(table, comparison):
    assert cl.retrieve(cl.volcano(comparison, **PYDESEQ2)).height == 3
    # A column that names one group is one comparison too.
    assert cl.retrieve(cl.volcano(table.filter(pl.col("group") == "a"))).height == 2


def test_missing_pvalues_are_left_out(comparison):
    adjusted = cl.retrieve(cl.volcano(comparison, **PYDESEQ2))
    assert adjusted["gene"].to_list() == ["G1", "G2", "G3"]
    raw = cl.volcano(
        comparison, **PYDESEQ2 | {"pvalue_column": "pvalue"}, use_adjusted_pvalue=False
    )
    assert cl.retrieve(raw)["gene"].to_list() == ["G1", "G2", "G3", "G5"]
    assert_frame_equal(cl.retrieve(cl.volcano(comparison.fill_null(np.nan), **PYDESEQ2)), adjusted)


@pytest.mark.parametrize("value", [None, np.nan, np.inf])
def test_a_pvalue_that_is_no_number_is_left_out(table, value):
    missing = table.with_columns(adjusted_p_value=pl.Series([2e-6, value, 0.3], strict=False))
    assert cl.retrieve(cl.volcano(missing, "a"))["name"].to_list() == ["G1"]


def test_markers_rank_one_comparison_by_score(comparison):
    grid = cl.markers(comparison, variable_column="gene", score_column="stat")
    (frame,) = _plotted_frames(grid)
    assert frame["gene"].to_list() == ["G2", "G5", "G1", "G3"]
    assert frame["rank"].to_list() == [0, 1, 2, 3]
    assert "vs. rest" not in str(grid.as_dict())


def test_markers_title_is_the_group(table):
    text = str(cl.markers(table).as_dict())
    assert "vs. rest" not in text
    assert "'text': 'a'" in text


@pytest.mark.parametrize("dtype", [pl.Categorical, pl.Enum(["b", "a"])])
def test_group_column_of_categories(table, dtype):
    categories = table.with_columns(pl.col("group").cast(dtype)).rename({"group": "cluster"})
    assert cl.retrieve(cl.volcano(categories, "a", group_column="cluster")).height == 2
    assert len(cl.markers(categories, group_column="cluster").figures) == 2


def test_group_column_of_numbers(table):
    numbers = table.with_columns(pl.Series("group", [0, 0, 1]))
    assert cl.retrieve(cl.volcano(numbers, "0")).height == 2


def test_tables_of_cytoplex(adata, tmp_path):
    cytoplex = pytest.importorskip("cytoplex")
    source = adata[:, :300].copy()
    source.uns = {}
    source.write_h5ad(tmp_path / "source.h5ad")
    cytoplex.convert(tmp_path / "source.h5ad", tmp_path / "source.cpx", layer="log1p")
    atlas = cytoplex.scan(tmp_path / "source.cpx").with_default_layer("log1p")
    # cytoplex 0.4 calls genes features.
    rank = getattr(atlas, "rank_genes_groups", None) or atlas.rank_features_groups
    results = rank(GROUP).collect()
    identifier = next(name for name in results.columns if name in ("gene_id", "feature_id"))
    assert cl.retrieve(cl.volcano(results, "Monocytes", variable_column=identifier)).height > 0
    assert len(cl.markers(results, variable_column=identifier).figures) > 1

    with pytest.raises(UnsupportedDataTypeError, match=r"\.collect\(\)"):
        cl.volcano(rank(GROUP), "Monocytes")


# ---- errors ----


@pytest.mark.parametrize(
    ("call", "error", "parts"),
    [
        pytest.param(
            lambda table: cl.volcano(table),
            InvalidArgumentError,
            ["2 groups", "'group'", "`group`", "['a', 'b']"],
            id="volcano-group-omitted",
        ),
        pytest.param(
            lambda table: cl.volcano(table, "A"),
            KeyNotFoundError,
            ["'A'", "did you mean 'a'?", "['a', 'b']"],
            id="volcano-unknown-group",
        ),
        pytest.param(
            lambda table: cl.markers(table, groups=["a", "zz"]),
            KeyNotFoundError,
            ["['zz']", "`groups`", "['a', 'b']"],
            id="markers-unknown-group",
        ),
        pytest.param(
            lambda table: cl.markers(table, groups=[]),
            EmptySelectionError,
            ["`groups` is empty"],
            id="markers-no-groups",
        ),
        pytest.param(
            lambda table: cl.volcano(table, "a", logfoldchange_column="log_fold_chnge"),
            KeyNotFoundError,
            ["`logfoldchange_column`", "did you mean 'log_fold_change'?", "Available columns"],
            id="volcano-misspelled-column",
        ),
        pytest.param(
            lambda table: cl.markers(table, score_column="statistics"),
            KeyNotFoundError,
            ["`score_column`", "did you mean 'statistic'?"],
            id="markers-misspelled-column",
        ),
        pytest.param(
            lambda table: cl.volcano(table.drop("name", "adjusted_p_value"), "a"),
            KeyNotFoundError,
            ["'name' (`variable_column`)", "'adjusted_p_value' (`pvalue_column`)"],
            id="volcano-missing-columns",
        ),
        pytest.param(
            lambda table: cl.volcano(table, "a", group_column="grup"),
            KeyNotFoundError,
            ["`group_column`", "did you mean 'group'?"],
            id="volcano-misspelled-group-column",
        ),
        pytest.param(
            lambda table: cl.volcano(table.head(2).drop("group"), "a"),
            InvalidArgumentError,
            ["`group` was passed", "`group_column`"],
            id="volcano-group-of-one-comparison",
        ),
        pytest.param(
            lambda table: cl.volcanos(table.head(2).drop("group"), ["a"]),
            InvalidArgumentError,
            ["`group_column`"],
            id="volcanos-one-comparison",
        ),
        pytest.param(
            lambda table: cl.volcano(table, "a", pvalue_column="statistic"),
            InvalidArgumentError,
            ["'statistic'", "between 0 and 1", "5.1"],
            id="volcano-not-pvalues",
        ),
        pytest.param(
            lambda table: cl.volcano(
                table.with_columns(pl.Series("adjusted_p_value", ["0.1", "NA", "0.2"])), "a"
            ),
            InvalidArgumentTypeError,
            ["'adjusted_p_value'", "`pvalue_column`", "null_values='NA'"],
            id="volcano-text-pvalues",
        ),
        pytest.param(
            lambda table: cl.markers(table.with_columns(pl.col("statistic").cast(pl.String))),
            InvalidArgumentTypeError,
            ["`score_column`", "String"],
            id="markers-text-scores",
        ),
        pytest.param(
            lambda table: cl.volcano(table, "a", group_by="cluster", min_fraction_expressed=0.1),
            InvalidArgumentError,
            ["`group_by`, `min_fraction_expressed`", "`group_column`"],
            id="volcano-arguments-of-a-ranking",
        ),
        pytest.param(
            lambda table: cl.markers(table, ranking_key="mine"),
            InvalidArgumentError,
            ["`ranking_key`"],
            id="markers-arguments-of-a-ranking",
        ),
        pytest.param(
            lambda table: cl.volcano(table, "a", logfoldchange_column="adjusted_p_value"),
            InvalidArgumentError,
            ["'adjusted_p_value'", "`logfoldchange_column` and `pvalue_column`"],
            id="volcano-column-named-twice",
        ),
        pytest.param(
            lambda table: cl.volcano(
                table.rename({"name": "significance"}), "a", variable_column="significance"
            ),
            InvalidArgumentError,
            ["`variable_column` and `significance_column`"],
            id="volcano-column-overwritten",
        ),
        pytest.param(
            lambda table: cl.markers(table.rename({"statistic": "rank"}), score_column="rank"),
            InvalidArgumentError,
            ["`score_column` and `rank_column`"],
            id="markers-column-named-twice",
        ),
        pytest.param(
            lambda table: cl.volcano(table.clear(), "a"),
            EmptySelectionError,
            ["no rows"],
            id="volcano-empty-table",
        ),
        pytest.param(
            lambda table: cl.markers(table.with_columns(group=pl.lit(None, dtype=pl.String))),
            EmptySelectionError,
            ["only nulls"],
            id="markers-null-groups",
        ),
        pytest.param(
            lambda table: cl.volcano(table.to_pandas(), "a"),
            UnsupportedDataTypeError,
            ["polars DataFrame", "from_pandas"],
            id="volcano-pandas",
        ),
        pytest.param(
            lambda table: cl.markers(table.lazy()),
            UnsupportedDataTypeError,
            ["LazyFrame", ".collect()"],
            id="markers-lazy",
        ),
    ],
)
def test_errors_of_a_table(table, call, error, parts):
    with pytest.raises(error) as raised:
        call(table)
    for part in parts:
        assert part in str(raised.value)


def test_group_stays_required_for_a_data_object(ranked):
    with pytest.raises(InvalidArgumentError, match="`group` is missing"):
        cl.volcano(ranked)


def test_group_column_needs_a_table(ranked):
    with pytest.raises(InvalidArgumentError, match="group_by='cell_type_lvl1'"):
        cl.volcano(ranked, "Monocytes", group_column=GROUP)


def test_unnamed_group_column_warns(table):
    """Several comparisons without a 'group' column repeat their genes."""
    with pytest.warns(CellestialWarning, match="`group_column`"):
        cl.volcano(table.rename({"group": "cluster"}))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CellestialWarning)
        cl.volcano(table.head(2).drop("group"))


def test_pandas_hint_keeps_the_index():
    """The conversion the error suggests keeps gene names that PyDESeq2 puts in the index."""
    results = pd.DataFrame(
        {"log2FoldChange": [2.0], "padj": [0.01]}, index=pd.Index(["G1"], name="gene")
    )
    plot = cl.volcano(pl.from_pandas(results.reset_index()), **PYDESEQ2)
    assert cl.retrieve(plot)["gene"].to_list() == ["G1"]
