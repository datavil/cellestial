"""
Tests for cytoplex Atlas support.

The real-data tests convert the bone marrow dataset to a cytoplex store and
compare every supported plot with the same plot of the source object. Small
synthetic stores cover symbols, lazy steps and stale columns.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import polars as pl
import pytest
import scanpy as sc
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

from cytoplex import cell_column, qc  # noqa: E402

# cytoplex 0.4 calls genes features.
RENAMED = hasattr(cytoplex.Atlas, "count_features")
gene_column = cytoplex.feature_column if RENAMED else cytoplex.gene_column
gene_mean_counts = qc.feature_mean_counts if RENAMED else qc.gene_mean_counts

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


def _method(atlas, name: str):
    """Return a method of the Atlas by its cytoplex 0.3 name."""
    return getattr(atlas, name.replace("genes", "features") if RENAMED else name)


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


def test_variables_frame_with_gene_embeddings(small):
    """A PCA keeps its gene loadings, which become columns of the variables frame."""
    atlas = small.pca(n_components=2, seed=0)
    (name,) = _container(atlas).variable_embeddings()
    frame = cl.build_frame(atlas, axis=1, include_dimensions=True)
    loadings = _container(atlas).variable_embeddings()[name]
    assert loadings.shape == (5, 2)
    np.testing.assert_allclose(
        frame.select(f"{name.upper()}1", f"{name.upper()}2").to_numpy(), loadings
    )


def test_metadata_tables_match_source(small, small_source):
    """The container hands out the same names and numbers as for the source object."""
    container, source = _container(small), _container(small_source)
    for table in ("observation_metadata", "variable_metadata"):
        result, expected = getattr(container, table)(), getattr(source, table)()
        assert list(result.index) == list(expected.index)
        assert list(result.columns) == list(expected.columns)
    assert container.observation_metadata()["threads"].to_list() == [1, 2, 3, 4]
    assert container.variable_metadata()["rank"].to_list() == [1, 2, 3, 4, 5]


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
    _method(small, "with_genes")(mean=gene_mean_counts()).sink_zarr(tmp_path / "mean.cpx")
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
        source = _method(atlas, "select_genes")(GENES).collect()
        options = {}
    for gene in GENES:
        columns = ["X_UMAP1", "X_UMAP2", gene]
        shared = cl.umap(source, gene, sampling="none", **options).data.select(columns)
        assert_frame_equal(shared, cl.umap(atlas, gene, sampling="none").data.select(columns))


# ---------------------------------------------------------------------------
# results computed on request
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ranked(adata):
    """The source object with its ranking and dendrogram computed by scanpy."""
    source = adata.copy()
    source.uns = {}
    source.raw = None
    sc.tl.rank_genes_groups(source, GROUP, method="wilcoxon", tie_correct=True, pts=True)
    return source


# The volcano of one group keeps every point: genes with equal p-values come in another order
# than scanpy's, so the sample of the non-significant ones would hold other genes.
RANKED_PLOTS = {
    "markers": lambda data, **by: cl.markers(data, n_genes=8, **by),
    "markers_groups": lambda data, **by: cl.markers(data, groups=["Monocytes", "B Cells"], **by),
    "volcano": lambda data, **by: cl.volcano(data, "B Cells", nonsignificant_subsample=None, **by),
    "volcano_fraction": lambda data, **by: cl.volcano(
        data, "B Cells", min_fraction_expressed=0.25, nonsignificant_subsample=None, **by
    ),
    "volcanos": lambda data, **by: cl.volcanos(
        data, ["B Cells", "Monocytes"], min_fraction_expressed=0.1, **by
    ),
    "dotplot": lambda data, **by: cl.dotplot(data, markers=True, n_genes=3, **by),
    "heatmap": lambda data, **by: cl.heatmap(data, markers=True, n_genes=3, aggregate=True, **by),
    "matrixplot": lambda data, **by: cl.matrixplot(data, markers=True, n_genes=3, **by),
    "stacked_violin": lambda data, **by: cl.stacked_violin(data, markers=True, n_genes=2, **by),
    "tracksplot": lambda data, **by: cl.tracksplot(data, markers=True, n_genes=2, **by),
}


@pytest.mark.parametrize("name", RANKED_PLOTS)
def test_ranked_plot_matches_source(atlas, ranked, name):
    options: dict[str, object] = {"group_by": GROUP}
    if name.startswith("volcano"):
        # scanpy 1 only has the fold change of the means in log space.
        options["rank_genes_kwargs"] = {"mean_in_log_space": True}
    plotted = _plotted_frames(RANKED_PLOTS[name](atlas, **options))
    expected = _plotted_frames(RANKED_PLOTS[name](ranked))
    assert len(plotted) == len(expected) > 0
    # scipy rounds p-values below 1e-307 to zero and cytoplex does not, which moves the
    # height those points are drawn at.
    clip = pl.col("^negative_log_pvalue$").clip(upper_bound=300)
    for frame, expected_frame in zip(plotted, expected, strict=True):
        assert_frame_equal(
            frame.with_columns(clip),
            expected_frame.with_columns(clip),
            check_row_order=False,
            abs_tol=2e-3,
            rel_tol=1e-3,
        )


def test_marker_genes_match_source(atlas, ranked):
    options = {"groups": ["B Cells", "Monocytes"], "n_genes": 6}
    expected = cl.marker_genes_dict(ranked, **options)
    assert cl.marker_genes_dict(atlas, group_by=GROUP, **options) == expected
    assert cl.marker_genes(atlas, group_by=GROUP, **options) == cl.marker_genes(ranked, **options)


def test_volcanos_rank_once(atlas, monkeypatch):
    calls = []
    ranking = _AtlasContainer.ranking

    def count(self, *args, **kwargs):
        calls.append(args)
        return ranking(self, *args, **kwargs)

    monkeypatch.setattr(_AtlasContainer, "ranking", count)
    cl.volcanos(atlas, ["B Cells", "Monocytes"], group_by=GROUP)
    assert len(calls) == 1


@pytest.mark.parametrize("plot", ["dotplot", "heatmap", "stacked_violin", "tracksplot"])
def test_dendrogram_matches_source(atlas, ranked, plot):
    options = {"keys": GENES, "group_by": GROUP, "dendrogram": True}
    if plot == "heatmap":
        options["aggregate"] = True
    plotted = _plotted_frames(getattr(cl, plot)(atlas, **options))
    expected = _plotted_frames(getattr(cl, plot)(ranked, **options))
    for frame, expected_frame in zip(plotted, expected, strict=True):
        assert_frame_equal(frame, expected_frame, abs_tol=1e-4)


def test_highest_expressed_genes_match_source(atlas, ranked):
    plotted = cl.highest_expressed_genes(atlas, n=12).data
    expected = cl.highest_expressed_genes(ranked, n=12).data
    assert plotted["variable"].unique(maintain_order=True).to_list() == (
        expected["variable"].unique(maintain_order=True).to_list()
    )
    assert_frame_equal(plotted, expected, check_dtypes=False, abs_tol=1e-3)


def test_ranking_names_genes_by_unique_symbol(small_source, tmp_path):
    """Symbols name the genes unless repeated, missing, or another gene's ID."""
    small_source.obs["group"] = ["b", "a", "a", "b"]
    small_source.var.loc["G5", "symbol"] = ""
    small_source.write_h5ad(tmp_path / "small.h5ad")
    plan = cytoplex.scan(tmp_path / "small.h5ad").with_default_layer("counts")
    names = cl.marker_genes(plan, group_by="group", groups=["b"], n_genes=5)
    assert sorted(names) == ["CD14", "G2", "G3", "G4", "G5"]
    cl.build_frame(plan, axis=0, variable_keys=names)


@pytest.mark.parametrize("identifier", ["GeneID:54094", "chr1:100-200"])
def test_gene_id_with_a_colon(tmp_path, identifier):
    """Only the first colon of `layer:gene_id` separates, so the ID stays whole."""
    names = [identifier, *(f"G{index}" for index in range(2, 21))]
    source = AnnData(
        np.random.default_rng(0).poisson(2, (60, 20)).astype(np.float32),
        obs=pd.DataFrame(
            {"group": pd.Categorical(["a", "b"] * 30)}, index=[f"c{index}" for index in range(60)]
        ),
        var=pd.DataFrame(index=names),
    )
    source.X[::2, 0] += 20
    source.write_h5ad(tmp_path / "colon.h5ad")
    plan = cytoplex.scan(tmp_path / "colon.h5ad").with_default_layer("counts")

    frame = cl.build_frame(plan, variable_keys=identifier)
    assert frame[identifier].to_list() == source.X[:, 0].tolist()
    assert cl.marker_genes(plan, group_by="group", groups=["a"], n_genes=1) == [identifier]
    for options in ({"markers": True, "n_genes": 3}, {"keys": [identifier, "G2"]}):
        plot = cl.dotplot(plan, group_by="group", **options)
        assert identifier in plot.data["variable"].cast(pl.String).to_list()


def test_group_too_small_to_rank(small):
    with pytest.raises(InvalidArgumentError, match="only one cell"):
        cl.markers(small, group_by="group")


def test_ranking_by_integer_groups(atlas):
    """A group of an integer column is named by its text, also for detection rates."""
    numbers = np.arange(atlas.count_cells()) % 3
    frame = pl.DataFrame({"cell_id": atlas.cell_ids(), "number": numbers})
    plan = atlas.join_cells(frame, on="cell_id")
    plot = cl.volcano(plan, "2", group_by="number", min_fraction_expressed=0.1)
    assert 0 < plot.data.height < _method(atlas, "count_genes")()


def test_detection_rates_of_boolean_groups(atlas):
    first = np.arange(atlas.count_cells()) % 2 == 0
    frame = pl.DataFrame({"cell_id": atlas.cell_ids(), "first": first})
    plan = atlas.join_cells(frame, on="cell_id")
    plot = cl.volcano(plan, "true", group_by="first", min_fraction_expressed=0.1)
    assert plot.data.height > 0


def test_dendrogram_of_one_group(atlas):
    plan = atlas.filter(cell_column(GROUP) == "B Cells")
    with pytest.raises(InvalidArgumentError, match="two groups"):
        cl.dotplot(plan, GENES, group_by=GROUP, dendrogram=True)


def test_filtered_groups_leave_the_dendrogram(atlas):
    plan = atlas.filter(cell_column(GROUP) != "B Cells")
    plot = cl.dotplot(plan, GENES, group_by=GROUP, dendrogram=True)
    assert "B Cells" not in plot.data[GROUP].cast(pl.String).to_list()


@pytest.mark.parametrize(
    ("plot", "error", "message"),
    [
        (lambda data: cl.markers(data), InvalidArgumentError, "group_by"),
        (lambda data: cl.volcano(data, "B Cells"), InvalidArgumentError, "group_by"),
        (lambda data: cl.volcanos(data, ["B Cells"]), InvalidArgumentError, "group_by"),
        (lambda data: cl.marker_genes(data), InvalidArgumentError, "group_by"),
        (lambda data: cl.heatmap(data, markers=True), InvalidArgumentError, "group_by"),
        (lambda data: cl.markers(data, group_by="cell_type_lvl"), KeyNotFoundError, GROUP),
        (lambda data: cl.markers(data, group_by=GROUP, modality="rna"), KeyNotFoundError, "modal"),
        (lambda data: cl.markers(data, group_by=GROUP, groups=["no"]), KeyNotFoundError, "no"),
        (lambda data: cl.volcano(data, "no", group_by=GROUP), KeyNotFoundError, "Available"),
        (
            lambda data: cl.volcano(
                data, "B Cells", group_by=GROUP, rank_genes_kwargs={"layer": "no"}
            ),
            InvalidArgumentError,
            "cannot rank",
        ),
        (
            lambda data: cl.volcano(
                data, "B Cells", group_by=GROUP, rank_genes_kwargs={"use_raw": False}
            ),
            InvalidArgumentError,
            "use_raw",
        ),
        (lambda data: cl.highest_expressed_genes(data, n=10**6), InvalidArgumentError, "only"),
        (
            lambda data: cl.dotplot(
                data, GENES, group_by=GROUP, dendrogram=True, dendrogram_key="stored"
            ),
            KeyNotFoundError,
            "dendrogram_key",
        ),
    ],
)
def test_computed_result_errors(atlas, plot, error, message):
    with pytest.raises(error, match=message):
        plot(atlas)


def test_dendrogram_needs_a_pca(small):
    with pytest.raises(KeyNotFoundError, match="X_pca"):
        cl.dotplot(small, ["CD14"], group_by="group", dendrogram=True)


def test_stored_ranking_checks_group_by(ranked):
    assert cl.marker_genes(ranked, group_by=GROUP) == cl.marker_genes(ranked)
    for function in (cl.markers, cl.marker_genes):
        with pytest.raises(InvalidArgumentError, match="does not match"):
            function(ranked, group_by="sample")


def test_elbow_matches_source(atlas, ranked):
    source = ranked.copy()
    sc.pp.highly_variable_genes(source, n_top_genes=500)
    sc.pp.pca(source, n_comps=10, random_state=0)
    genes = source.var_names[source.var["highly_variable"]].tolist()
    selected = _method(atlas, "select_genes")(genes)
    # From cytoplex 0.3 on, a PCA keeps to the stored highly variable genes unless told not to.
    parameters = inspect.signature(selected.pca).parameters
    every_gene = {name: None for name in ("genes", "features") if name in parameters}
    plan = selected.pca(n_components=10, seed=0, into="X_fresh", **every_gene)
    expected = cl.elbow(source, n_pcs=8).data
    for key in ("X_fresh", "fresh"):
        plotted = cl.elbow(plan, n_pcs=8, pca_key=key).data
        assert_frame_equal(plotted, expected, check_dtypes=False, abs_tol=1e-4)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({}, KeyNotFoundError, "variance"),  # an embedding computed elsewhere
        ({"pca_key": "no"}, KeyNotFoundError, "pca_key"),
        ({"modality": "rna"}, KeyNotFoundError, "modal"),
    ],
)
def test_elbow_errors(atlas, options, error, message):
    with pytest.raises(error, match=message):
        cl.elbow(atlas, **options)


def test_unsupported_data_names_atlas():
    with pytest.raises(UnsupportedDataTypeError, match="Atlas"):
        cl.umap("not data", "leiden")
