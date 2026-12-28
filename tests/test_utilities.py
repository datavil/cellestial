"""Tests for cellestial.util.utilities, internal helpers."""

import re
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest
from anndata import AnnData
from ggrust import scale_color_manual, theme
from ggrust.plot.core import FeatureSpec

import cellestial as cl
from cellestial.util.errors import (
    CellestialWarning,
    InvalidArgumentError,
    InvalidArgumentTypeError,
    KeyNotFoundError,
    UnsupportedDataTypeError,
)
from cellestial.util.operations import retrieve
from cellestial.util.utilities import (
    _BRIGHT_DUSK,
    _CATEGORY_COLORS,
    _are_observation_features,
    _are_observations,
    _are_variable_features,
    _are_variables,
    _automatic_point_size,
    _build_tooltips,
    _categorical_scale,
    _color_gradient,
    _determine_axis,
    _drop_nonfinite_rows,
    _fill_gradient,
    _is_observation_feature,
    _is_observation_key,
    _is_variable_feature,
    _is_variable_key,
    _range_inclusive,
    _resolve_embedding_key,
    _resolve_midpoint,
    _select_variable_keys,
    _wrap_legend,
)


def test_drop_nonfinite_rows_is_silent_and_column_scoped():
    """Only selected numeric columns should control silent row filtering."""
    frame = pl.DataFrame(
        {
            "value": [1.0, None, np.nan, np.inf, -np.inf, 2.0],
            "tooltip": [np.nan, 1.0, 2.0, 3.0, 4.0, np.inf],
            "group": ["a", "b", "c", "d", "e", "f"],
        }
    )

    with warnings.catch_warnings(record=True) as caught:
        filtered = _drop_nonfinite_rows(frame, ["value", "group"])

    assert caught == []
    assert filtered["value"].to_list() == [1.0, 2.0]
    assert filtered["tooltip"].to_list()[0] != filtered["tooltip"].to_list()[0]
    assert np.isinf(filtered["tooltip"].to_list()[1])


# ---- _build_tooltips ----


def test_build_tooltips_basic():
    result = _build_tooltips(
        tooltips=["col_a", "col_b"],
        cluster_name="Cluster",
        key=None,
    )
    assert isinstance(result, FeatureSpec)


def test_build_tooltips_none_string():
    result = _build_tooltips(tooltips="none", cluster_name="Cluster")
    assert result == "none"


def test_build_tooltips_clustering_mode():
    result = _build_tooltips(
        tooltips=["leiden", "n_genes"],
        cluster_name="Cluster",
        key="leiden",
        clustering=True,
    )
    assert isinstance(result, FeatureSpec)


def test_build_tooltips_with_title():
    result = _build_tooltips(
        tooltips=["col_a"],
        cluster_name="Cluster",
        title="My Title",
    )
    assert isinstance(result, FeatureSpec)


# ---- _range_inclusive ----


def test_range_inclusive_normal():
    result = _range_inclusive(0, 10, 5)
    assert len(result) >= 2
    assert result[0] == 0


def test_range_inclusive_small_range():
    result = _range_inclusive(0.1, 0.3, 3)
    assert len(result) >= 2


def test_range_inclusive_zero_range():
    result = _range_inclusive(5.0, 5.0, 3)
    assert result == [5.0]


# ---- _automatic_point_size ----


def test_automatic_point_size_keeps_the_total_volume():
    counts = [1_000, 2_700, 8_000, 17_000]
    volumes = [count * _automatic_point_size(count) ** 3 for count in counts]
    assert volumes == pytest.approx([volumes[0]] * len(counts))
    assert _automatic_point_size(17_000) == pytest.approx(1.3)


@pytest.mark.parametrize(("count", "size"), [(0, 4.0), (1, 4.0), (300, 4.0), (10**8, 0.1)])
def test_automatic_point_size_is_limited(count, size):
    assert _automatic_point_size(count) == size


def test_automatic_point_size_falls_to_a_tenth_at_a_million_cells():
    sizes = [_automatic_point_size(count) for count in (17_000, 17_001, 100_000, 1_000_000)]
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[1] == pytest.approx(1.3, rel=1e-3)
    assert sizes[-1] == pytest.approx(0.1)


def test_embedding_plots_use_the_automatic_size_unless_given(adata):
    automatic = cl.umap(adata).as_dict()["layers"][0]["size"]
    assert automatic == pytest.approx(_automatic_point_size(adata.n_obs))
    assert cl.umap(adata, size=0.8).as_dict()["layers"][0]["size"] == 0.8


# ---- _categorical_scale ----


@pytest.mark.parametrize("aesthetic", ["color", "fill"])
@pytest.mark.parametrize("dtype", [pl.String, pl.Enum])
def test_categorical_scale_never_changes_the_earlier_colors(aesthetic, dtype):
    """Adding categories leaves the colors of the others alone; nulls do not count."""
    names = [f"{index:02d}" for index in range(90)]

    def values(count: int) -> list[str]:
        series = pl.Series(
            [*names[:count], None], dtype=dtype(names) if dtype is pl.Enum else dtype
        )
        scale = _categorical_scale(series, aesthetic).as_dict()
        assert scale["aesthetic"] == aesthetic
        return scale["values"]

    assert len(set(_CATEGORY_COLORS)) == 90
    assert _CATEGORY_COLORS[:30] == _BRIGHT_DUSK
    for count in (0, 4, 30, 31, 90):
        assert values(count) == _CATEGORY_COLORS[:count]


def test_categorical_scale_keeps_colors_when_categories_are_filtered_out():
    names = [str(index) for index in range(17)]
    series = pl.Series(["12", "5", "12"], dtype=pl.Enum(names))
    values = _categorical_scale(series, "color").as_dict()["values"]
    assert values == [_CATEGORY_COLORS[5], _CATEGORY_COLORS[12]]


def test_categorical_scale_warns_when_categories_share_a_color():
    names = [str(index) for index in range(100)]
    with pytest.warns(CellestialWarning, match=r"`barcode` has more categories.*scale_color_hue"):
        scale = _categorical_scale(pl.Series("barcode", names), "color")
    assert scale.as_dict()["values"] == _CATEGORY_COLORS + _CATEGORY_COLORS[:10]
    # positions 5 and 95 share a color even though only two are plotted
    with pytest.warns(CellestialWarning, match="2 plotted"):
        _categorical_scale(pl.Series(["5", "95"], dtype=pl.Enum(names)), "color")


# ---- category_colors ----


def _one_cell_per_group(count: int) -> AnnData:
    """Return data with `count` groups of one cell each, the cells in group order."""
    names = [f"group {index}" for index in range(count)]
    data = AnnData(
        np.zeros((count, 1), dtype="float32"),
        obs=pd.DataFrame(
            {"group": pd.Categorical(names, categories=names)},
            index=[f"cell {index}" for index in range(count)],
        ),
    )
    data.obsm["X_umap"] = np.column_stack([np.arange(count), np.arange(count)]).astype("float32")
    return data


def _drawn_point_colors(plot) -> list[str]:
    """Return the colors of the drawn points from left to right, without the legend."""
    svg = (plot + theme(legend_position="none")).to_svg()
    points = []
    for circle in re.findall(r"<circle[^>]*>", svg):
        x = re.search(r'cx="([^"]+)"', circle)
        color = re.search(r'fill="(#[0-9a-fA-F]{6})"', circle)
        points.append((float(x[1]), color[1].lower()))
    return [color for _, color in sorted(points)]


@pytest.mark.parametrize("count", [1, 17, 90])
def test_category_colors_are_the_colors_of_the_plot(count):
    data = _one_cell_per_group(count)
    assert _drawn_point_colors(cl.umap(data, "group", size=3)) == cl.category_colors(count)


def test_category_colors_repeat_as_in_the_plot():
    data = _one_cell_per_group(100)
    with pytest.warns(CellestialWarning, match="has more categories"):
        plot = cl.umap(data, "group", size=3)
    colors = cl.category_colors(100)
    assert _drawn_point_colors(plot) == colors
    assert colors[90:] == colors[:10]
    assert len(set(colors)) == 90


def test_category_colors_of_filtered_groups_keep_their_position():
    data = _one_cell_per_group(100)
    colors = cl.category_colors(100)
    kept = cl.umap(data, "group", groups=["group 5", "group 12", "group 97"], size=3)
    assert _drawn_point_colors(kept) == [colors[5], colors[12], colors[97]]


def test_category_colors_validates_the_number():
    assert cl.category_colors(0) == []
    assert cl.category_colors(np.int64(2)) == cl.category_colors(2)
    for wrong in (2.0, "2", True, None, ["a", "b"]):
        with pytest.raises(InvalidArgumentTypeError, match="`n` must be an integer"):
            cl.category_colors(wrong)
    with pytest.raises(InvalidArgumentError, match="received -1"):
        cl.category_colors(-1)


def test_category_colors_returns_a_new_list():
    cl.category_colors(3).clear()
    assert len(cl.category_colors(90)) == 90


def _rendered_colors(plot) -> set[str]:
    """Return the palette colors found in the drawn plot."""
    svg = plot.to_svg().lower()
    return {color for color in _CATEGORY_COLORS if color in svg}


def test_plots_of_a_few_groups_keep_the_colors_of_the_full_plot(adata):
    key, groups = "leiden_res_0.50", ["5", "12"]
    expected = {_CATEGORY_COLORS[5], _CATEGORY_COLORS[12]}
    assert _rendered_colors(cl.umap(adata, key)) == set(_CATEGORY_COLORS[:17])
    assert _rendered_colors(cl.umap(adata, key, groups=groups)) == expected
    assert _rendered_colors(cl.umap(adata, key) + cl.highlight(groups)) == expected


def test_highlight_keeps_a_scale_of_the_user(adata):
    plot = cl.umap(adata, "cell_type_lvl1") + scale_color_manual(values=["#010203"] * 4)
    assert not _rendered_colors(plot + cl.highlight("Monocytes"))


def test_umap_draws_more_categories_than_the_palette(adata):
    """`leiden_res_2.00` has 35 clusters, more than the palette's 30 colors."""
    assert adata.obs["leiden_res_2.00"].nunique() > 30
    assert "<svg" in cl.umap(adata, "leiden_res_2.00").to_svg()


@pytest.mark.parametrize(("gradient"), [_color_gradient, _fill_gradient])
def test_gradient_without_a_high_color_uses_the_dusk_blues(gradient):
    """The low color leads into the ramp; a middle color ends at the darkest blue."""
    series = pl.Series([0.0, 1.0, 2.0])
    ramp = gradient(series, color_low="#e6e6e6").as_dict()["colors"]
    assert (ramp[0], ramp[1], ramp[-1]) == ("#e6e6e6", "#b3d4ff", "#012854")
    assert gradient(series, color_low="#e6e6e6", color_mid="red").as_dict()["high"] == "#012854"


# ---- _color_gradient ----


def test_color_gradient_no_mid():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _color_gradient(series, color_low="white", color_high="red")
    assert isinstance(result, FeatureSpec)


def test_color_gradient_with_mid_mean():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _color_gradient(
        series, color_low="white", color_mid="yellow", color_high="red", midpoint="mean"
    )
    assert isinstance(result, FeatureSpec)


def test_color_gradient_with_mid_median():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _color_gradient(
        series, color_low="white", color_mid="yellow", color_high="red", midpoint="median"
    )
    assert isinstance(result, FeatureSpec)


def test_color_gradient_with_midpoint_value():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _color_gradient(
        series, color_low="white", color_mid="yellow", color_high="red", midpoint="mid"
    )
    assert isinstance(result, FeatureSpec)


def test_color_gradient_with_mid_float():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _color_gradient(
        series, color_low="white", color_mid="yellow", color_high="red", midpoint=1.5
    )
    assert isinstance(result, FeatureSpec)


# ---- _fill_gradient ----


def test_fill_gradient_no_mid():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _fill_gradient(series, color_low="white", color_high="red")
    assert isinstance(result, FeatureSpec)


def test_fill_gradient_with_mid_mean():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _fill_gradient(
        series, color_low="white", color_mid="yellow", color_high="red", midpoint="mean"
    )
    assert isinstance(result, FeatureSpec)


def test_fill_gradient_with_mid_median():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _fill_gradient(
        series, color_low="white", color_mid="yellow", color_high="red", midpoint="median"
    )
    assert isinstance(result, FeatureSpec)


def test_fill_gradient_with_mid_mid():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _fill_gradient(
        series, color_low="white", color_mid="yellow", color_high="red", midpoint="mid"
    )
    assert isinstance(result, FeatureSpec)


def test_fill_gradient_with_mid_float():
    series = pl.Series("x", [1.0, 2.0, 3.0])
    result = _fill_gradient(
        series, color_low="white", color_mid="yellow", color_high="red", midpoint=2.0
    )
    assert isinstance(result, FeatureSpec)


@pytest.mark.parametrize("midpoint", ["mean", "median", "mid"])
def test_resolve_midpoint_ignores_nonfinite_values(midpoint):
    """Calculated midpoints should use only finite values."""
    series = pl.Series("x", [None, np.nan, -np.inf, -2.0, 0.0, 2.0, np.inf])

    assert _resolve_midpoint(series, midpoint) == pytest.approx(0.0)


def test_resolve_midpoint_accepts_negative_value_within_range():
    """Negative numeric midpoints remain valid when they are within range."""
    series = pl.Series("x", [-3.0, -1.0, 2.0])

    assert _resolve_midpoint(series, -1.5) == -1.5


@pytest.mark.parametrize("midpoint", [-3.0, 3.0])
def test_resolve_midpoint_rejects_value_outside_range(midpoint):
    """Numeric midpoints must fall within the finite data range."""
    series = pl.Series("x", [-2.0, 0.0, 2.0])

    with pytest.raises(ValueError, match="within the finite data range"):
        _resolve_midpoint(series, midpoint)


@pytest.mark.parametrize("midpoint", [np.nan, np.inf, -np.inf])
def test_resolve_midpoint_rejects_nonfinite_value(midpoint):
    """Numeric midpoints must themselves be finite."""
    series = pl.Series("x", [-2.0, 0.0, 2.0])

    with pytest.raises(ValueError, match="must be finite"):
        _resolve_midpoint(series, midpoint)


def test_resolve_midpoint_rejects_boolean():
    """Booleans should not be interpreted as numeric midpoints."""
    series = pl.Series("x", [0.0, 1.0])

    with pytest.raises(TypeError, match="midpoint"):
        _resolve_midpoint(series, True)


def test_resolve_midpoint_rejects_series_without_finite_values():
    """Calculated midpoint modes require at least one finite value."""
    series = pl.Series("x", [None, np.nan, np.inf, -np.inf])

    with pytest.raises(ValueError, match="without finite data values"):
        _resolve_midpoint(series, "median")


# ---- _wrap_legend ----


def test_wrap_legend_small():
    frame = pl.DataFrame({"color_col": ["a", "b", "c"]})
    result = _wrap_legend(frame, fill=None, color="color_col")
    assert isinstance(result, FeatureSpec)


def test_wrap_legend_large_fill():
    frame = pl.DataFrame({"fill_col": [str(i) for i in range(15)]})
    result = _wrap_legend(frame, fill="fill_col", color=None)
    assert isinstance(result, FeatureSpec)


def test_wrap_legend_large_color():
    frame = pl.DataFrame({"color_col": [str(i) for i in range(15)]})
    result = _wrap_legend(frame, fill=None, color="color_col")
    assert isinstance(result, FeatureSpec)


# ---- _is_variable_key / _are_variables / _is_observation_key / _are_observations ----


def test_is_variable_key_true(adata):
    assert _is_variable_key(adata, "CD3D") is True


def test_is_variable_key_false(adata):
    assert _is_variable_key(adata, "leiden") is False


def test_is_variable_key_none(adata):
    assert _is_variable_key(adata, None) is False


def test_are_variables_true(adata):
    assert _are_variables(adata, ["CD3D", "LYZ"]) is True


def test_are_variables_false(adata):
    assert _are_variables(adata, ["CD3D", "leiden"]) is False


def test_are_variables_none(adata):
    assert _are_variables(adata, None) is False


def test_is_observation_key_true(adata):
    assert _is_observation_key(adata, "leiden") is True


def test_is_observation_key_false(adata):
    assert _is_observation_key(adata, "CD3D") is False


def test_is_observation_key_none(adata):
    assert _is_observation_key(adata, None) is False


def test_are_observations_true(adata):
    assert _are_observations(adata, ["leiden"]) is True


def test_are_observations_false(adata):
    assert _are_observations(adata, ["CD3D"]) is False


def test_are_observations_none(adata):
    assert _are_observations(adata, None) is False


# ---- _is_observation_feature / _are_observation_features ----


def test_is_observation_feature_obs_col(adata):
    assert _is_observation_feature(adata, "leiden") is True


def test_is_observation_feature_gene(adata):
    assert _is_observation_feature(adata, "CD3D") is True


def test_is_observation_feature_false(adata):
    assert _is_observation_feature(adata, "NOT_REAL") is False


def test_is_observation_feature_none(adata):
    assert _is_observation_feature(adata, None) is False


def test_are_observation_features_true(adata):
    assert _are_observation_features(adata, ["leiden", "CD3D"]) is True


def test_are_observation_features_false(adata):
    assert _are_observation_features(adata, ["NOT_REAL"]) is False


def test_are_observation_features_none(adata):
    assert _are_observation_features(adata, None) is False


# ---- _is_variable_feature / _are_variable_features ----


def test_is_variable_feature_true(adata):
    # var columns typically include things like 'n_cells_by_counts'
    var_cols = list(adata.var.columns)
    if var_cols:
        assert _is_variable_feature(adata, var_cols[0]) is True


def test_is_variable_feature_false(adata):
    assert _is_variable_feature(adata, "NOT_REAL") is False


def test_is_variable_feature_none(adata):
    assert _is_variable_feature(adata, None) is False


def test_are_variable_features_true(adata):
    var_cols = list(adata.var.columns)
    if len(var_cols) >= 2:
        assert _are_variable_features(adata, var_cols[:2]) is True


def test_are_variable_features_false(adata):
    assert _are_variable_features(adata, ["NOT_REAL"]) is False


def test_are_variable_features_none(adata):
    assert _are_variable_features(adata, None) is False


# ---- _select_variable_keys ----


def test_select_variable_keys_mixed(adata):
    result = _select_variable_keys(adata, ["CD3D", "leiden", "LYZ"])
    assert "CD3D" in result
    assert "LYZ" in result
    assert "leiden" not in result


def test_select_variable_keys_none(adata):
    assert _select_variable_keys(adata, None) == []


# ---- _determine_axis ----


def test_determine_axis_obs(adata):
    assert _determine_axis(adata, ["leiden"]) == 0


def test_determine_axis_var(adata):
    var_cols = list(adata.var.columns)
    if var_cols:
        assert _determine_axis(adata, var_cols[:1]) == 1


def test_determine_axis_string_key(adata):
    assert _determine_axis(adata, "CD3D") == 0


def test_determine_axis_invalid(adata):
    with pytest.raises(KeyNotFoundError, match="NOT_REAL_KEY_xyz"):
        _determine_axis(adata, ["NOT_REAL_KEY_xyz"])


# ---- _resolve_embedding_key ----


def test_resolve_embedding_embedding_key_uppercases(adata):
    assert _resolve_embedding_key(adata, "umap", "X_umap2d", xy=(1, 2)) == "X_UMAP2D"


def test_resolve_embedding_embedding_key_already_upper(adata):
    assert _resolve_embedding_key(adata, "umap", "X_UMAP", xy=(1, 2)) == "X_UMAP"


def test_resolve_embedding_embedding_key_no_warning(adata):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _resolve_embedding_key(adata, "umap", "anything", xy=(1, 2))
    cellestial_warnings = [w for w in caught if issubclass(w.category, CellestialWarning)]
    assert cellestial_warnings == []


def test_resolve_embedding_exact_match_silent(adata):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _resolve_embedding_key(adata, "umap", None, xy=(1, 2))
    assert result == "X_UMAP"
    cellestial_warnings = [w for w in caught if issubclass(w.category, CellestialWarning)]
    assert cellestial_warnings == []


@pytest.mark.parametrize("dimensions", ["umap", "pca", "tsne"])
def test_resolve_embedding_exact_match_all_families(adata, dimensions):
    result = _resolve_embedding_key(adata, dimensions, None, xy=(1, 2))
    assert result == f"X_{dimensions.upper()}"


def test_resolve_embedding_fallback_single_candidate_warns(adata):
    local = adata.copy()
    local.obsm["X_umap2d"] = local.obsm.pop("X_umap")
    with pytest.warns(CellestialWarning, match=r"X_umap2d"):
        result = _resolve_embedding_key(local, "umap", None, xy=(1, 2))
    assert result == "X_UMAP2D"


def test_resolve_embedding_fallback_shape_aware(adata):
    local = adata.copy()
    n_obs = local.n_obs
    local.obsm.pop("X_umap")
    local.obsm["X_umap2d"] = np.zeros((n_obs, 2))
    local.obsm["X_umap3d"] = np.zeros((n_obs, 3))
    # 3rd axis requested -> 2D candidate is insufficient, pick 3D
    with pytest.warns(CellestialWarning):
        result = _resolve_embedding_key(local, "umap", None, xy=(1, 3))
    assert result == "X_UMAP3D"


def test_resolve_embedding_fallback_tie_break_shortest(adata):
    local = adata.copy()
    n_obs = local.n_obs
    local.obsm.pop("X_umap")
    local.obsm["X_umap_long_name"] = np.zeros((n_obs, 2))
    local.obsm["X_umap_a"] = np.zeros((n_obs, 2))
    with pytest.warns(CellestialWarning):
        result = _resolve_embedding_key(local, "umap", None, xy=(1, 2))
    assert result == "X_UMAP_A"


def test_resolve_embedding_no_candidate_raises(adata):
    local = adata.copy()
    for key in list(local.obsm.keys()):
        if key.upper().startswith("X_UMAP"):
            local.obsm.pop(key)
    with pytest.raises(KeyNotFoundError, match="X_UMAP"):
        _resolve_embedding_key(local, "umap", None, xy=(1, 2))


def test_resolve_embedding_unsupported_type():
    with pytest.raises(UnsupportedDataTypeError):
        _resolve_embedding_key("not anndata", "umap", None, xy=(1, 2))


def test_resolve_embedding_bare_form_exact_silent(adata):
    """Only `umap` in obsm (no scanpy `X_` prefix) -> silent, returns `UMAP`."""
    local = adata.copy()
    local.obsm["umap"] = local.obsm.pop("X_umap")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _resolve_embedding_key(local, "umap", None, xy=(1, 2))
    assert result == "UMAP"
    cellestial_warnings = [w for w in caught if issubclass(w.category, CellestialWarning)]
    assert cellestial_warnings == []


def test_resolve_embedding_bare_form_prefix_warns(adata):
    """Only `UMAP_2D` in obsm -> matches bare prefix, warns and picks it."""
    local = adata.copy()
    n_obs = local.n_obs
    local.obsm.pop("X_umap")
    local.obsm["UMAP_2D"] = np.zeros((n_obs, 2))
    with pytest.warns(CellestialWarning, match="UMAP_2D"):
        result = _resolve_embedding_key(local, "umap", None, xy=(1, 2))
    assert result == "UMAP_2D"


def test_resolve_embedding_canonical_wins_over_bare(adata):
    """When both `X_UMAP` and `UMAP` exist, canonical `X_UMAP` is preferred."""
    local = adata.copy()
    n_obs = local.n_obs
    local.obsm["UMAP"] = np.zeros((n_obs, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _resolve_embedding_key(local, "umap", None, xy=(1, 2))
    assert result == "X_UMAP"
    cellestial_warnings = [w for w in caught if issubclass(w.category, CellestialWarning)]
    assert cellestial_warnings == []


# ---- get_mapping / retrieve error paths ----


def test_retrieve_invalid_type():
    with pytest.raises(TypeError):
        retrieve("not a plot")
