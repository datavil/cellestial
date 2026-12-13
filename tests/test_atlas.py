"""
Tests for cytoplex Atlas support.

The real-data tests convert the bone marrow dataset to a cytoplex store and
compare every supported plot with the same plot of the source object. Small
synthetic stores cover symbols, lazy steps and stale columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from anndata import AnnData
from ggrust import aes
from polars.testing import assert_frame_equal

import cellestial as cl
from cellestial.frames._container import _AtlasContainer, _container
from cellestial.util.errors import (
    AmbiguousVariableError,
    DuplicateKeysError,
    InvalidArgumentError,
    KeyNotFoundError,
    UnsupportedDataTypeError,
    VariableNotFoundError,
)
from cellestial.util.utilities import _is_atlas

cytoplex = pytest.importorskip("cytoplex")

from cytoplex import cell_column, gene_column, qc  # noqa: E402

GROUP = "cell_type_lvl1"
GENES = ["CD3D", "MS4A1", "LYZ", "NKG7"]


@pytest.fixture(scope="module")
def atlas(adata, tmp_path_factory):
    """The bone marrow dataset as a cytoplex store, with its embeddings."""
    folder = tmp_path_factory.mktemp("atlas")
    source = adata.copy()
    source.uns = {}
    source.write_h5ad(folder / "source.h5ad")
    cytoplex.convert(folder / "source.h5ad", folder / "source.cpx", layer="log1p")
    plan = cytoplex.scan(folder / "source.cpx").with_default_layer("log1p")
    for name in ("X_pca", "X_tsne", "X_umap"):
        plan = plan.with_embedding(name, np.ascontiguousarray(adata.obsm[name]))
    return plan


@pytest.fixture
def small_source():
    """Four cells, genes named by ID with a repeated symbol, a missing one, and clashes."""
    observations = pd.DataFrame(
        {
            "group": pd.Categorical(["b", "a", None, "b"], categories=["b", "a"]),
            "score": [1.5, np.nan, 2.0, 3.0],
            "G2": [9, 9, 9, 9],
            "threads": [1, 2, 3, 4],
        },
        index=list("wxyz"),
    )
    variables = pd.DataFrame(
        {"symbol": ["CD14", "DUP", "DUP", None, "threads_gene"], "rank": [1, 2, 3, 4, 5]},
        index=["G1", "G2", "G3", "G4", "G5"],
    )
    return AnnData(np.arange(20, dtype=np.float32).reshape(4, 5), obs=observations, var=variables)


@pytest.fixture
def small(small_source, tmp_path):
    small_source.write_h5ad(tmp_path / "small.h5ad")
    cytoplex.convert(tmp_path / "small.h5ad", tmp_path / "small.cpx", layer="counts")
    return cytoplex.scan(tmp_path / "small.cpx").with_default_layer("counts")


def _plotted_frames(plot) -> list[pl.DataFrame]:
    """Return the data of a plot, or of each panel of a grid."""
    figures = getattr(plot, "figures", None)
    if figures is None:
        return [plot.data]
    return [frame for figure in figures if figure is not None for frame in _plotted_frames(figure)]


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------


def test_container_dispatch(atlas, adata):
    assert _is_atlas(atlas)
    assert not _is_atlas(adata)
    assert isinstance(_container(atlas), _AtlasContainer)


@pytest.mark.parametrize("include_dimensions", [False, True, 2])
def test_observations_frame_matches_source(atlas, adata, include_dimensions):
    arguments = {
        "axis": 0,
        "variable_keys": GENES,
        "include_dimensions": include_dimensions,
    }
    assert_frame_equal(cl.build_frame(atlas, **arguments), cl.build_frame(adata, **arguments))


def test_variables_frame_matches_source(atlas, adata):
    assert_frame_equal(cl.build_frame(atlas, axis=1), cl.build_frame(adata, axis=1))


def test_small_frame_matches_source(small, small_source):
    """Missing values and category order survive, in the observations and the variables."""
    frame = cl.build_frame(small, axis=0)
    assert_frame_equal(frame, cl.build_frame(small_source, axis=0))
    assert frame["group"].dtype == pl.Enum(["b", "a"])
    assert frame["group"].null_count() == 1
    assert cl.build_frame(small, axis=1)["symbol"].to_list() == [
        "CD14",
        "DUP",
        "DUP",
        None,
        "threads_gene",
    ]


def test_frame_selection_and_identifiers(small):
    frame = cl.build_frame(small, axis=0, metadata_columns="threads", observation_id_column=None)
    assert frame.columns == ["threads"]
    frame = cl.build_frame(small, axis=0, metadata_columns=[], observation_id_column="cell")
    assert frame.columns == ["cell"]
    assert frame["cell"].to_list() == list("wxyz")
    frame = cl.build_frame(small, axis=1, metadata_columns=["rank"], variable_id_column=None)
    assert frame.columns == ["rank"]


def test_column_wins_over_variable_of_the_same_name(small, small_source):
    """`G2` is a metadata column and a gene: the column already in the frame stays."""
    frame = cl.build_frame(small, variable_keys=["G2", "G1"])
    assert_frame_equal(frame, cl.build_frame(small_source, variable_keys=["G2", "G1"]))
    assert frame["G2"].to_list() == [9, 9, 9, 9]


def test_frame_errors(small):
    with pytest.raises(KeyNotFoundError, match=r"\['scor'\].*Did you mean 'score'"):
        cl.build_frame(small, axis=0, metadata_columns=["scor"])
    with pytest.raises(InvalidArgumentError, match="collides"):
        cl.build_frame(small, axis=0, observation_id_column="score")
    with pytest.raises(InvalidArgumentError, match="collides"):
        cl.build_frame(small, axis=1, variable_id_column="rank")
    with pytest.raises(InvalidArgumentError, match="collides"):
        cl.build_frame(small, axis=0, observation_id_column="score", include_dimensions=-1)
    with pytest.raises(DuplicateKeysError):
        cl.build_frame(small, variable_keys=["G1", "G1"])
    with pytest.raises(InvalidArgumentError, match="`axis` parameter must be specified"):
        cl.build_frame(small)


# ---------------------------------------------------------------------------
# variables
# ---------------------------------------------------------------------------


def test_variable_by_symbol_or_id(small):
    frame = cl.build_frame(small, variable_keys=["CD14", "G1", "G3"], metadata_columns=[])
    assert frame["CD14"].to_list() == frame["G1"].to_list() == [0.0, 5.0, 10.0, 15.0]
    assert frame["G3"].to_list() == [2.0, 7.0, 12.0, 17.0]


def test_repeated_symbol_is_ambiguous(small):
    with pytest.raises(AmbiguousVariableError, match=r"`DUP`.*\['G2', 'G3'\]"):
        cl.build_frame(small, variable_keys="DUP")


@pytest.mark.parametrize("key", [1, ("G1", "G2")])
def test_non_string_variable_is_not_found(small, key):
    with pytest.raises(VariableNotFoundError):
        cl.build_frame(small, variable_keys=[key])


def test_gene_id_wins_over_symbol(small_source, tmp_path):
    """`G2` is both a gene ID and the symbol of `G1`."""
    small_source.var["symbol"] = ["G2", "B", "C", "D", "E"]
    small_source.write_h5ad(tmp_path / "source.h5ad")
    cytoplex.convert(tmp_path / "source.h5ad", tmp_path / "source.cpx", layer="counts")
    plan = cytoplex.scan(tmp_path / "source.cpx").with_default_layer("counts")
    frame = cl.build_frame(plan, variable_keys="G2", metadata_columns=[])
    assert frame["G2"].to_list() == [1.0, 6.0, 11.0, 16.0]


def test_unknown_variable_suggests_symbols(small):
    with pytest.raises(VariableNotFoundError, match="Did you mean 'CD14'"):
        cl.build_frame(small, variable_keys="CD41")


def test_missing_default_layer(small_source, tmp_path):
    small_source.write_h5ad(tmp_path / "source.h5ad")
    cytoplex.convert(tmp_path / "source.h5ad", tmp_path / "source.cpx", layer="counts")
    plan = cytoplex.scan(tmp_path / "source.cpx")
    assert cl.build_frame(plan, axis=0).height == 4
    with pytest.raises(KeyNotFoundError, match="with_default_layer"):
        cl.build_frame(plan, variable_keys="G1")


# ---------------------------------------------------------------------------
# lazy plans
# ---------------------------------------------------------------------------


def test_plan_steps_are_applied(small):
    plan = small.with_cells(total=qc.total_counts()).filter(cell_column("threads") > 1)
    frame = cl.build_frame(plan, variable_keys="G1")
    assert frame["Barcode"].to_list() == ["x", "y", "z"]
    assert frame["total"].to_list() == [35.0, 60.0, 85.0]
    assert frame["G1"].to_list() == [5.0, 10.0, 15.0]


def test_stale_column_is_left_out_unless_named(small, tmp_path):
    small.with_cells(total=qc.total_counts()).sink_zarr(tmp_path / "total.cpx")
    stored = cytoplex.scan(tmp_path / "total.cpx").with_default_layer("counts")
    plan = stored.filter(gene_column("rank") > 2)
    assert "total" in cl.build_frame(stored, axis=0).columns
    assert "total" not in cl.build_frame(plan, axis=0).columns
    with pytest.raises(KeyNotFoundError, match="'total' was computed before"):
        cl.build_frame(plan, axis=0, metadata_columns=["total"])


def test_stale_gene_column_is_left_out_unless_named(small, tmp_path):
    small.with_genes(mean=qc.gene_mean_counts()).sink_zarr(tmp_path / "mean.cpx")
    stored = cytoplex.scan(tmp_path / "mean.cpx").with_default_layer("counts")
    plan = stored.filter(cell_column("threads") > 1)
    assert "mean" in cl.build_frame(stored, axis=1).columns
    assert "mean" not in cl.build_frame(plan, axis=1).columns
    with pytest.raises(KeyNotFoundError, match="'mean' was computed before"):
        cl.build_frame(plan, axis=1, metadata_columns=["mean"])


def test_gene_removed_by_a_filter(small):
    plan = small.filter(gene_column("rank") > 2)
    assert cl.build_frame(plan, axis=1)["Variable"].to_list() == ["G3", "G4", "G5"]
    with pytest.raises((KeyNotFoundError, VariableNotFoundError), match="G1"):
        cl.build_frame(plan, variable_keys="G1")


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

PLOTS = {
    "umap": lambda data: cl.umap(data, GROUP),
    "umap_gene": lambda data: cl.umap(data, "CD3D"),
    "tsne": lambda data: cl.tsne(data, GROUP),
    "pca": lambda data: cl.pca(data, GROUP, xy=(2, 3)),
    "umaps": lambda data: cl.umaps(data, [GROUP, "LYZ"]),
    "expression": lambda data: cl.expression(data, "LYZ"),
    "blend": lambda data: cl.blend(data, ["CD3D", "LYZ"]),
    "embedding_density": lambda data: cl.embedding_density(data, group_by=GROUP),
    "violin": lambda data: cl.violin(data, "LYZ", group_by=GROUP),
    "violins": lambda data: cl.violins(data, ["n_genes", "pct_counts_mt"]),
    "boxplot": lambda data: cl.boxplot(data, "n_genes", group_by=GROUP),
    "histogram": lambda data: cl.histogram(data, "n_genes"),
    "variable_axis": lambda data: cl.histogram(data, "mean_counts"),
    "ridge": lambda data: cl.ridge(data, "LYZ", group_by=GROUP),
    "scatter": lambda data: cl.scatter(data, aes(x="n_genes", y="LYZ")),
    "bar": lambda data: cl.bar(data, aes(x=GROUP)),
    "plot": lambda data: cl.plot(data, aes(x=GROUP, y="n_genes")),
    "xyplot": lambda data: cl.xyplot(data, "n_genes", "LYZ", mapping=aes(color=GROUP)),
    "xyplot_embedding": lambda data: cl.xyplot(data, "X_UMAP1", "LYZ"),
    "heatmap": lambda data: cl.heatmap(data, GENES, group_by=GROUP, max_rows=None),
    "matrixplot": lambda data: cl.matrixplot(data, GENES, group_by=GROUP),
    "dotplot": lambda data: cl.dotplot(data, {"T": GENES[:1], "Other": GENES[1:]}, group_by=GROUP),
    "stacked_violin": lambda data: cl.stacked_violin(data, GENES, group_by=GROUP),
    "tracksplot": lambda data: cl.tracksplot(data, GENES, group_by=GROUP),
    "annotated_heatmap": lambda data: cl.annotated_heatmap(data, GENES, group_by=GROUP),
}


@pytest.mark.parametrize("name", PLOTS)
def test_plot_matches_source(atlas, adata, name):
    plotted, expected = PLOTS[name](atlas), PLOTS[name](adata)
    assert type(plotted) is type(expected)
    plotted_frames, expected_frames = _plotted_frames(plotted), _plotted_frames(expected)
    assert len(plotted_frames) == len(expected_frames) > 0
    for frame, expected_frame in zip(plotted_frames, expected_frames, strict=True):
        assert_frame_equal(frame, expected_frame)


def test_computed_embedding_is_plotted(atlas):
    """An embedding a lazy step adds is found by name without being stored."""
    plan = atlas.pca(n_components=3, seed=0, into="fresh")
    columns = cl.pca(plan, GROUP, embedding_key="fresh").data.columns
    assert {"FRESH1", "FRESH2"} <= set(columns)
    assert "FRESH3" not in columns


def test_embedding_density_reads_once(atlas, monkeypatch):
    """The category order comes from the frame, not from a second read of the cells."""

    def fail(self):
        raise AssertionError("the cell table was read again")

    monkeypatch.setattr(_AtlasContainer, "observation_metadata", fail)
    frame = cl.embedding_density(atlas, group_by=GROUP).data
    assert isinstance(frame[GROUP].dtype, pl.Enum)


@pytest.mark.parametrize("share", ["frame", "panel"])
def test_one_read_serves_several_plots(atlas, share):
    """A shared frame, or a collected panel of genes, plots the same values as the Atlas."""
    if share == "frame":
        source = atlas
        options = {"frame": cl.build_frame(atlas, variable_keys=GENES, include_dimensions=2)}
    else:
        source = atlas.select_genes(GENES).collect()
        options = {}
    for gene in GENES:
        columns = ["X_UMAP1", "X_UMAP2", gene]
        shared = cl.umap(source, gene, sampling="none", **options).data.select(columns)
        assert_frame_equal(shared, cl.umap(atlas, gene, sampling="none").data.select(columns))


# ---------------------------------------------------------------------------
# what an Atlas cannot provide
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "plot",
    [
        lambda data: cl.markers(data),
        lambda data: cl.volcano(data, group="a"),
        lambda data: cl.elbow(data),
        lambda data: cl.highest_expressed_genes(data),
        lambda data: cl.marker_genes(data),
        lambda data: cl.dotplot(data, GENES, group_by=GROUP, dendrogram=True),
        lambda data: cl.heatmap(data, markers=True),
    ],
)
def test_stored_results_point_to_the_conversion(atlas, plot):
    with pytest.raises(UnsupportedDataTypeError, match="to_anndata"):
        plot(atlas)


def test_unsupported_data_names_atlas():
    with pytest.raises(UnsupportedDataTypeError, match="Atlas"):
        cl.umap("not data", "leiden")
