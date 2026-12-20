import re

import pytest
from ggrust import aes, scale_fill_brewer
from ggrust.plot.core import PlotSpec
from ggrust.plot.subplots import SupPlotsSpec

import cellestial as cl
from cellestial.util.errors import ConflictingLengthError
from cellestial.util.utilities import _BRIGHT_DUSK

# ---- scatter ----


def test_scatter_requires_mapping(adata):
    """Scatter requires mapping."""
    plot = cl.scatter(
        adata,
        mapping=aes(x="n_genes_by_counts", y="pct_counts_in_top_50_genes"),
        geom_color="grey",
        alpha=0.6,
    )
    assert isinstance(plot, PlotSpec)


def test_scatter_color_via_mapping(adata, group_key):
    """Scatter color via mapping."""
    plot = cl.scatter(
        adata,
        mapping=aes(
            x="n_genes_by_counts",
            y="pct_counts_in_top_50_genes",
            color=group_key,
        ),
        alpha=0.6,
    )
    assert isinstance(plot, PlotSpec)


def test_scatter_without_mapping_raises(adata):
    """Scatter without mapping raises."""
    with pytest.raises(TypeError, match="mapping"):
        cl.scatter(adata)


# ---- bar ----


def test_bar_basic(adata, cluster_key):
    """Bar basic."""
    plot = cl.bar(adata, mapping=aes(cluster_key, fill="predicted_doublet"))
    assert isinstance(plot, PlotSpec)


def test_bar_categorical_fill(adata, group_key, cluster_key):
    """Bar categorical fill."""
    plot = cl.bar(adata, mapping=aes(group_key, fill=cluster_key))
    assert isinstance(plot, PlotSpec)


# ---- xyplot / xyplots ----


def test_xyplot_basic(adata):
    """Xyplot basic."""
    plot = cl.xyplot(
        adata,
        x="n_genes_by_counts",
        y="pct_counts_in_top_50_genes",
        geom_color="grey",
    )
    assert isinstance(plot, PlotSpec)


def test_xyplot_mapping_overrides(adata, group_key):
    """Xyplot mapping overrides."""
    plot = cl.xyplot(
        adata,
        x="n_genes_by_counts",
        y="pct_counts_in_top_50_genes",
        mapping=aes(color=group_key),
    )
    assert isinstance(plot, PlotSpec)


def test_xyplots_sequence_xy(adata):
    """Xyplots sequence xy."""
    plot = cl.xyplots(
        adata,
        x=["n_genes_by_counts", "total_counts"],
        y=["pct_counts_mt", "pct_counts_ribo"],
    )
    assert isinstance(plot, SupPlotsSpec)


def test_xyplots_scalar_x(adata):
    """Xyplots scalar x."""
    plot = cl.xyplots(
        adata,
        x="n_genes_by_counts",
        y=["pct_counts_mt", "pct_counts_ribo"],
    )
    assert isinstance(plot, SupPlotsSpec)


def test_xyplots_conflicting_lengths_raise_specific_error(adata):
    """Incompatible pair lengths raise the public, correctly spelled error."""
    with pytest.raises(ConflictingLengthError):
        cl.xyplots(
            adata,
            x=["n_genes_by_counts", "total_counts"],
            y=["pct_counts_mt", "pct_counts_ribo", "pct_counts_in_top_50_genes"],
        )

    assert issubclass(ConflictingLengthError, ValueError)


# ---- plot ----


def test_plot_smoke(adata):
    """Plot smoke."""
    # `plot` requires axis to build the frame
    plot = cl.plot(adata, axis=0, include_dimensions=2)
    assert isinstance(plot, PlotSpec)


# ---- frame narrowing: custom tooltips on shared frames and the variable axis ----


def test_xyplots_custom_metadata_tooltip(adata):
    """Xyplots custom metadata tooltip."""
    # Regression: the shared xyplots frame must contain a custom tooltip column
    # that is not one of the x/y/mapping fields.
    obs_column = "log1p_total_counts"
    plot = cl.xyplots(
        adata,
        x=["n_genes_by_counts", "total_counts"],
        y=["pct_counts_mt", "pct_counts_ribo"],
        tooltips=[obs_column],
    )
    assert isinstance(plot, SupPlotsSpec)
    for panel in plot.as_dict()["figures"]:
        assert obs_column in panel["data"]


def test_xyplot_variable_axis_custom_tooltip(adata):
    """Xyplot variable axis custom tooltip."""
    # Regression: on the variable axis, a var-metadata tooltip field outside
    # x/y must still be materialised into the frame.
    plot = cl.xyplot(
        adata,
        x="mean_counts",
        y="total_counts",
        axis=1,
        tooltips=["n_cells_by_counts"],
    )
    assert isinstance(plot, PlotSpec)
    assert "n_cells_by_counts" in plot.as_dict()["data"]


def test_xyplot_add_keys_materializes_obs_metadata_and_gene(adata):
    """Xyplot add keys materializes obs metadata and gene."""
    plot = cl.xyplot(
        adata,
        x="n_genes_by_counts",
        y="pct_counts_mt",
        add_keys=["log1p_total_counts", "MS4A1"],
        tooltips="none",
    )
    assert isinstance(plot, PlotSpec)
    data_columns = plot.as_dict()["data"].columns
    assert "log1p_total_counts" in data_columns
    assert "MS4A1" in data_columns


def test_xyplot_variable_axis_add_keys_materializes_var_metadata(adata):
    """Xyplot variable axis add keys materializes var metadata."""
    plot = cl.xyplot(
        adata,
        x="mean_counts",
        y="total_counts",
        axis=1,
        add_keys="n_cells_by_counts",
        tooltips="none",
    )
    assert isinstance(plot, PlotSpec)
    assert "n_cells_by_counts" in plot.as_dict()["data"].columns


def test_xyplots_add_keys_materializes_shared_frame_columns(adata):
    """Xyplots add keys materializes shared frame columns."""
    plot = cl.xyplots(
        adata,
        x="n_genes_by_counts",
        y=["pct_counts_mt", "pct_counts_ribo"],
        add_keys=["log1p_total_counts", "MS4A1"],
        tooltips="none",
    )
    assert isinstance(plot, SupPlotsSpec)
    for panel in plot.as_dict()["figures"]:
        panel_columns = panel["data"].columns
        assert "log1p_total_counts" in panel_columns
        assert "MS4A1" in panel_columns


def _fills(plot: PlotSpec) -> set[str]:
    """Return the colors drawn in the bars of a plot."""
    return set(re.findall(r'fill="(#[0-9a-f]{6})"', plot.to_svg().lower()))


def test_bar_shares_the_colors_of_the_embedding(adata, group_key):
    """A categorical fill uses the palette of `umap`; a later scale replaces it."""
    first, second = _BRIGHT_DUSK[:2]
    plot = cl.bar(adata, mapping=aes(group_key, fill=group_key))
    assert {first, second} <= _fills(plot)

    replaced = _fills(plot + scale_fill_brewer(palette="Set2"))
    assert "#66c2a5" in replaced
    assert first not in replaced


def test_bar_without_a_categorical_fill_adds_no_scale(adata, group_key):
    """Only a column of categories gets the palette."""
    plot = cl.bar(adata, mapping=aes(group_key))
    assert not plot.as_dict().get("scales")


def _points(function, adata, mapping) -> PlotSpec:
    """Draw two metadata columns with `scatter` or `xyplot`."""
    x, y = "n_genes_by_counts", "total_counts"
    if function is cl.scatter:
        return cl.scatter(adata, mapping=aes(x, y, **mapping))
    return cl.xyplot(adata, x, y, mapping=aes(**mapping))


@pytest.mark.parametrize("function", [cl.scatter, cl.xyplot])
@pytest.mark.parametrize("aesthetic", ["color", "fill"])
def test_points_share_the_colors_of_the_embedding(adata, group_key, function, aesthetic):
    """Categories use the palette of `umap`, numbers keep the default gradient."""

    def color_scales(column: str) -> list[dict]:
        spec = _points(function, adata, {aesthetic: column}).as_dict()
        return [s for s in spec.get("scales", []) if s["aesthetic"] == aesthetic]

    (scale,) = color_scales(group_key)
    (umap_scale,) = cl.umap(adata, group_key).as_dict()["scales"]
    assert scale["values"] == umap_scale["values"] == _BRIGHT_DUSK[: len(scale["values"])]
    assert not color_scales("pct_counts_mt")
