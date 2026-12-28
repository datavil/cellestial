from __future__ import annotations

__lazy_modules__ = ["anndata", "ggrust", "ggrust.plot.core", "mudata"]

from typing import TYPE_CHECKING, Any, Literal

import polars as pl
from anndata import AnnData
from ggrust import (
    aes,
    element_line,
    element_rect,
    geom_blank,
    geom_point,
    ggplot,
    ggtb,
    guide_legend,
    guides,
    scale_size,
    scale_size_area,
    scale_x_continuous,
    scale_y_continuous,
    theme,
)
from ggrust.plot.core import FeatureSpec
from mudata import MuData

from cellestial.frames import build_frame
from cellestial.single.heatmap.utilities import (
    _CELL_SIZE,
    _CHARACTER_WIDTH,
    _MARGIN,
    _check_markers_flag,
    _fixed_cell_layout,
    _key_groups_guide,
    _key_groups_theme,
    _reject_removed_key_label_text,
    _resolve_key_groups,
    _resolve_rank_genes_groups_args,
    _sort_integer_like_groups,
)
from cellestial.themes import _THEME_DOTPLOT
from cellestial.util import (
    _check_dendrogram_groups,
    _color_gradient,
    _dendrogram_line_theme,
    _dendrogram_y_axis,
    _fill_gradient,
    _get_dendrogram_tree,
    _resolve_tooltips,
    _validate_tooltips,
    _warn,
)
from cellestial.util.dendrogram import _GEOM_LINE_UNIT
from cellestial.util.errors import (
    InvalidArgumentError,
    KeyNotFoundError,
    _did_you_mean,
    _unsupported_data_type,
)
from cellestial.util.utilities import (
    _container_column,
    _dendrogram_source,
    _is_atlas,
    _ranking_source,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from cytoplex import Atlas
    from ggrust.plot.core import PlotSpec

_DOT_SIZE_MAX = 0.8  # diameter of a 100% dot as a fraction of the cell width
_PERCENTAGE_BREAKS = [25, 50, 75, 100]
_POINT_PIXELS_PER_SIZE = 2.2  # point diameter in pixels per unit of size
_LEGEND_WIDTH = 70  # pixels
_LEGEND_HEIGHT = 400  # pixels; fits the color bar and size legend


def _check_sort_by(sort_by: str | Sequence[str] | None, *, columns: list[str]) -> None:
    """Raise unless every `sort_by` column is one the dotplot frame will hold."""
    if sort_by is None:
        return
    requested = [sort_by] if isinstance(sort_by, str) else list(sort_by)
    missing = [column for column in requested if column not in columns]
    if not missing:
        return
    hint = _did_you_mean(missing, columns)
    msg = (
        f"`sort_by` column(s) {missing!r} not found. "
        + (f"{hint} " if hint else "")
        + f"Sort by one of the dotplot columns: {columns!r} "
        "(the defaults are named by `percentage_column` and `mean_column`)."
    )
    raise KeyNotFoundError(msg)


def dotplot(
    data: AnnData | MuData | Atlas,
    keys: Sequence[str] | Mapping[str, Sequence[str]] | None = None,
    group_by: str | None = None,
    *,
    modality: str | None = None,
    markers: bool = False,
    ranking_key: str = "rank_genes_groups",
    n_genes: int = 5,
    groups: Sequence[str] | None = None,
    mapping: FeatureSpec | None = None,
    expression_threshold: float = 0,
    size_scale: float = 1.0,
    variable_column: str = "variable",
    color_low: str = "#ececec",
    color_mid: str | None = None,
    color_high: str | None = None,
    midpoint: Literal["mean", "median", "mid"] | float = "mid",
    sort_by: str | Sequence[str] | None = None,
    sort_order: Literal["ascending", "descending"] = "descending",
    percentage_column: str = "percent_expressed",
    mean_column: str = "mean_expression",
    rectangle: bool = True,
    dendrogram: bool = False,
    dendrogram_color: str = "black",
    dendrogram_size: float = 0.5,
    dendrogram_key: str | None = None,
    rectangle_size: float = 0.8,
    rectangle_color: str = "#3f3f3f",
    rectangle_kwargs: dict | None = None,
    key_labels: bool = True,
    key_labels_bracket_size: float = 0.6,
    key_labels_bracket_color: str = "black",
    key_labels_width: float = 0.6,
    tooltips: Literal["none"] | Sequence[str] | FeatureSpec | None = None,
    interactive: bool = False,
    **geom_kwargs,
) -> PlotSpec:
    """
    Dotplot.

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        The single-cell data object.
    keys : Sequence[str] | Mapping[str, Sequence[str]] | None, default=None
        Variable keys to include, placed on the x-axis. A mapping assigns
        keys to group labels (no key in more than one group). Must be
        `None` when `markers` is set.
    modality : str | None, default=None
        Which modality's stored analysis results to use when `markers` or
        `dendrogram` is enabled. Required for a multimodal object holding more
        than one modality, and not accepted otherwise.
    group_by : str | None, default=None
        The key to group the data by. Inferred from a precomputed ranking
        when `markers` is set.
    markers : bool, default=False
        Whether to derive `keys` from a precomputed ranking, read from
        `ranking_key`.
    ranking_key : str, default='rank_genes_groups'
        The key under which the precomputed ranking is stored on `data`.
        Ignored when `markers` is False.
    n_genes : int, default=5
        Number of top genes to take per group when `markers` is set.
    groups : Sequence[str] | None, default=None
        Subset of groups to include when `markers` is set;
        `None` keeps all groups in their stored order.
    mapping : FeatureSpec | None, default=None
        Aesthetic mappings for the plot, the result of `aes()`.
    expression_threshold : float, default=0
        A cell counts as expressing a key when its value is above this
        threshold; sets the percentage shown as dot size.
    size_scale : float, default=1.0
        Scaling factor for the point sizes in the plot. At 1 a dot for 100% of
        cells is 80% of a cell wide; keep it below 1.25 so dots stay in their cells.
    variable_column : str, default='variable'
        Name for the variable column after unpivoting.
    color_low : str, default='#ececec'
        Color for low values in the gradient.
    color_mid : str | None, default=None
        Color for mid values in the gradient.
    color_high : str | None, default=None
        Color for high values in the gradient. `None` continues from `color_low`
        through the blues of the dusk palette, light to dark.
    midpoint : {'mean', 'median', 'mid'} | float, default='mid'
        Midpoint for the color gradient.
    sort_by : str | Sequence[str] | None, default=None
        The column or columns to sort the results by.
    sort_order : str, default='descending'
        The sort order, either 'ascending' or 'descending'.
    percentage_column : str, default='percent_expressed'
        The name of the percentage column.
    mean_column : str, default='mean_expression'
        The name of the mean expression column.
    rectangle : bool, default=True
        Whether to add a rectangle border around the data area
    dendrogram : bool, default=False
        Whether to add a dendrogram for the `group_by` axis.
        Uses the precomputed dendrogram, computing one if not already present.
        When True, group order is determined by the dendrogram.
    dendrogram_color : str, default='black'
        Color of the dendrogram segments.
    dendrogram_size : float, default=0.5
        Size (thickness) of the dendrogram segments.
    dendrogram_key : str | None, default=None
        Specific key holding the precomputed dendrogram.
        By default, `dendrogram_{group_by}` is used.
    rectangle_size : float, default=0.8
        Size (thickness) of the rectangle border.
    rectangle_color : str, default='#3f3f3f'
        Color of the rectangle border.
    rectangle_kwargs : dict | None, default=None
        Additional parameters for the border's `element_rect` (e.g. `linetype`).
    key_labels : bool, default=True
        Whether to draw bracket labels above the plot when `keys` is a mapping.
    key_labels_bracket_size : float, default=0.6
        Size (thickness) of the bracket lines.
    key_labels_bracket_color : str, default='black'
        Color of the bracket lines.
    key_labels_width : float, default=0.6
        Bracket width (in column units) for a singleton group. Multi-key groups
        extend `key_labels_width / 2` past the first and last key on each side.
    tooltips: {'none'} | Sequence[str] | FeatureSpec | None, default=None
        Tooltips to show when hovering over the geom.
        Accepts Sequence[str] or result of `layer_tooltips()` for more complex tooltips.
        Use 'none' to disable tooltips.
    interactive : bool, default=False
        Whether to make the plot interactive.
    **geom_kwargs : Any
        Additional keyword arguments for the geom_point layer. `color` and
        `stroke` set the outline of the dots; `stroke=0` removes it.

    Returns
    -------
    PlotSpec
        Dotplot.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.
    InvalidArgumentTypeError
        If `markers` is not a bool (pass a ranking name as `ranking_key`).
    KeyNotFoundError
        If `markers` is enabled and the requested ranking result or
        group is missing, or if `sort_by` names a column the dotplot does
        not compute.
    DuplicateKeysError
        If a key appears more than once in `keys`.
    DendrogramMismatchError
        If `dendrogram` is set and the dendrogram lacks groups present in the data,
        or one must be computed for a grouping with categories that have no cells.
    ValueError
        If `keys` and `group_by` are missing while `markers` is
        disabled.

    Notes
    -----
    When `dendrogram=True` and the requested dendrogram is absent from
    `data.uns`, plot construction computes it and stores the result in
    `data.uns`. This mutates the input `AnnData`. Precompute the dendrogram
    under `dendrogram_key` to avoid mutation during plotting. The groups are
    clustered by their mean PCA position, or by their mean expression when the
    data has at most 50 variables or no PCA.

    An Atlas stores neither, so both are computed on each call: `markers` ranks
    the genes by `group_by`, which it then requires, and `dendrogram` clusters
    the groups by their mean position in the embedding `X_pca`.

    Examples
    --------
    A simple dotplot.

    .. jupyter-execute::

        import scanpy as sc
        from ggrust import *

        import cellestial as cl

        data = cl.datasets.bone_marrow()

        markers = ["C1QA", "PSAP", "CD79A", "CD79B", "CST3", "LYZ"]

        dot = cl.dotplot(
            data,
            keys=markers,
            group_by="cell_type_lvl1",
        )
        dot

    Dotplot allows dendrograms among the groups.

    .. jupyter-execute::
        :emphasize-lines: 5

        dot = cl.dotplot(
            data,
            keys=markers,
            group_by="cell_type_lvl1",
            dendrogram=True,
        )
        dot


    Modify the dendrogram and rectangle borders.

    .. jupyter-execute::
        :emphasize-lines: 6-9

        dot = cl.dotplot(
            data,
            keys=markers,
            group_by="cell_type_lvl1",
            dendrogram=True,
            dendrogram_color="gray",
            dendrogram_size=1,
            rectangle_color="gray",
            rectangle_size=3,
        )
        dot

    Plot the top genes from a precomputed ranking:

    .. jupyter-execute::

        sc.tl.rank_genes_groups(data, groupby="cell_type_lvl1")
        cl.dotplot(data, markers=True, n_genes=5)

    """
    # HANDLE: Data types
    if not isinstance(data, (AnnData, MuData)) and not _is_atlas(data):
        raise _unsupported_data_type(data, AnnData, MuData, "Atlas")

    _check_markers_flag(markers)
    if markers:
        results, local_group_by = _ranking_source(
            data, modality, group_by, ranking_key=ranking_key
        )
        keys, group_by = _resolve_rank_genes_groups_args(
            results,
            ranking_key=ranking_key,
            n_genes=n_genes,
            groups=groups,
            keys=keys,
            group_by=local_group_by,
        )
        group_by = _container_column(data, modality, group_by)
    elif keys is None or group_by is None:
        missing = [
            name for name, value in (("keys", keys), ("group_by", group_by)) if value is None
        ]
        msg = (
            f"`keys` and `group_by` are required when `markers=False`; missing {missing}. "
            "Pass both, or set `markers=True` to take them from a stored ranking."
        )
        raise InvalidArgumentError(msg)

    _check_sort_by(sort_by, columns=[group_by, variable_column, mean_column, percentage_column])

    mapping = mapping or aes()

    _reject_removed_key_label_text(geom_kwargs, "dotplot")
    # RESOLVE: dict `keys` into a flat list while preserving mapping order
    keys, key_groups = _resolve_key_groups(keys, key_labels=key_labels)

    # BUILD: dataframe. Only `group_by` is needed from the observation metadata;
    # the cell identifier is unused by the dotplot aggregation.
    frame = build_frame(
        data=data,
        axis=0,
        variable_keys=keys,
        observation_id_column=None,
        metadata_columns=[group_by],
    )
    # WARN: negative expression makes the percent-expressed (dot size) misleading
    overall_min = frame.select(pl.min_horizontal(pl.col(keys).min())).item()
    if overall_min is not None and overall_min < 0:
        _warn(
            "Expression matrix contains negative values, which suggests scaled data. "
            "Dot size (percentage of cells above `expression_threshold`, default 0) assumes "
            "non-negative expression and may be misleading here; pass raw or "
            "log-normalized expression, or set `expression_threshold` explicitly."
        )
    # DROP: rows with null group_by to avoid null labels downstream
    frame = frame.filter(pl.col(group_by).is_not_null())

    # CRITICAL PARTS: Dataframe Operations
    # 1. Aggregate per group while wide, so the unpivoted frame holds
    # groups x keys rows instead of cells x keys.
    # Cast to the dtype unpivot would supercast the keys to.
    value_dtype = frame.head(0).select(keys).unpivot(value_name=mean_column).schema[mean_column]
    finite_values = [pl.col(key).cast(value_dtype).filter(pl.col(key).is_finite()) for key in keys]
    percentage_names = [f"__cellestial_percentage_{index}" for index in range(len(keys))]
    frame = frame.group_by(group_by, maintain_order=True).agg(
        [values.mean().alias(key) for values, key in zip(finite_values, keys, strict=True)]
        + [
            (values > expression_threshold).mean().mul(100).alias(name)
            for values, name in zip(finite_values, percentage_names, strict=True)
        ]
    )
    # 2. Unpivot means and percentages; both unpivots keep the same row order.
    means = frame.unpivot(
        on=keys, index=group_by, variable_name=variable_column, value_name=mean_column
    )
    percentages = frame.unpivot(on=percentage_names, index=group_by, value_name=percentage_column)
    # Keys with no finite value in a group get no row.
    frame = means.with_columns(percentages[percentage_column]).filter(
        pl.col(mean_column).is_not_null()
    )
    # HANDLE: Sorting pseudo-categorical integer labels numerically when possible.
    frame = _sort_integer_like_groups(frame, group_by=group_by)
    # perform sorting
    if sort_by is not None:
        frame = frame.sort(
            by=sort_by,
            descending=(sort_order == "descending"),
        )

    # DETERMINE: y order of groups
    if dendrogram:
        tree = _get_dendrogram_tree(
            *_dendrogram_source(data, modality, group_by, use_key=dendrogram_key),
            use_key=dendrogram_key,
        )
        y_order_groups = list(tree.ordered_labels)
        _check_dendrogram_groups(
            y_order_groups,
            frame[group_by].cast(pl.String).unique().to_list(),
            group_by=group_by,
            require_all=False,
        )
    else:
        y_order_groups = (
            frame.select(group_by).unique(maintain_order=True)[group_by].cast(pl.String).to_list()
        )

    # ASSIGN: numeric _x / _y positions
    x_keys = list(keys)
    n_x = len(x_keys)
    n_y = len(y_order_groups)
    x_position = {k: i for i, k in enumerate(x_keys)}
    y_position = {g: i for i, g in enumerate(y_order_groups)}
    frame = frame.with_columns(
        pl.col(variable_column)
        .replace_strict(x_position, return_dtype=pl.Float64)
        .alias("position_x"),
        pl.col(group_by)
        .cast(pl.String)
        .replace_strict(y_position, return_dtype=pl.Float64)
        .alias("position_y"),
    )

    # HANDLE: tooltips
    tooltips = _resolve_tooltips(
        tooltips,
        data=data,
        variable_keys=[],
        defaults=[group_by, variable_column, mean_column, percentage_column],
    )
    _validate_tooltips(tooltips, frame)

    # BUILD: Dotplot
    # Dots are filled by expression and outlined, unless `mapping` claims the color
    # or the shape cannot hold a fill.
    mapped = mapping.as_dict()
    is_fillable = "shape" not in mapped and geom_kwargs.get("shape", 21) in range(21, 26)
    use_fill = "fill" in mapped or ("color" not in mapped and is_fillable)
    color_or_fill = "fill" if use_fill else "color"
    _gradient = _fill_gradient if use_fill else _color_gradient

    # DEFINE: mapping with defaults
    _mapping = {
        "x": "position_x",
        "y": "position_y",
        "size": percentage_column,
        color_or_fill: mean_column,
    }
    _mapping.update(mapping.as_dict())
    legend_titles = [
        title
        for aesthetic in ("size", color_or_fill)
        if isinstance(title := _mapping.get(aesthetic), str)
    ] or [""]

    # Adjust point size range (keeps aes(size=...) mapping and its legend).
    # Percentage sizes are in x units (one unit is one cell), so dots shrink with
    # the cells when the canvas is resized instead of spilling into their neighbors.
    size_max = _DOT_SIZE_MAX * size_scale
    size_min = size_max * 0.1
    point_kwargs: dict[str, Any] = {}
    if use_fill and is_fillable:
        point_kwargs["shape"] = 21
        point_kwargs["stroke"] = 0.35
        if "color" not in mapped:
            point_kwargs["color"] = "#1f1f1f"
    if _mapping["size"] == percentage_column and "size" not in geom_kwargs:
        point_kwargs["size_unit"] = "x"
        # Dot area is proportional to the share, so groups with no expressing cells get no dot.
        # Legend keys ignore `size_unit`; draw them in pixels at the default cell size.
        legend_sizes = [
            size_max * (percentage / 100) ** 0.5 * _CELL_SIZE / _POINT_PIXELS_PER_SIZE
            for percentage in _PERCENTAGE_BREAKS
        ]
        _size_scale = scale_size_area(
            max_size=size_max,
            limits=[0, 100],
            breaks=_PERCENTAGE_BREAKS,
            guide=guide_legend(override_aes={"size": legend_sizes}),
        )
    else:
        # Other size mappings or a constant `size` stay in pixels, sized for the default cell.
        pixels_per_cell = _CELL_SIZE / _POINT_PIXELS_PER_SIZE
        _size_scale = scale_size(
            range=[size_min * pixels_per_cell, size_max * pixels_per_cell],
            trans="sqrt",
            breaks=_PERCENTAGE_BREAKS,
        )
    point_kwargs.update(geom_kwargs)
    if use_fill and is_fillable and "size_unit" in point_kwargs:
        # The outline would draw a ring around a dot of size zero, so leave those out.
        point_kwargs["data"] = frame.filter(pl.col(percentage_column) > 0)

    dtplt = (
        ggplot(frame)
        + geom_point(
            aes(**_mapping),
            tooltips=tooltips,
            **point_kwargs,
        )
        # Empty groups draw no dot but still count for the range of the colors.
        + geom_blank(aes(**_mapping))
        + _gradient(
            frame[mean_column],
            color_low=color_low,
            color_mid=color_mid,
            color_high=color_high,
            midpoint=midpoint,
        )
        + _size_scale
    )

    # AXES: discrete labels via continuous breaks; tight limits keep ticks against the rectangle
    data_top = n_y - 0.5
    y_max_limit = data_top
    dtplt += scale_x_continuous(
        breaks=list(range(n_x)),
        labels=x_keys,
        limits=[-0.5, n_x - 0.5],
        expand=[0, 0],
    )
    # DENDROGRAM (right side, along y-axis): the tree orders and labels the groups
    if dendrogram:
        dtplt += _dendrogram_y_axis(tree, limits=[-0.5, y_max_limit])
    else:
        dtplt += scale_y_continuous(
            breaks=list(range(n_y)),
            labels=y_order_groups,
            limits=[-0.5, y_max_limit],
            expand=[0, 0],
        )

    # KEY-GROUP brackets across the panel from the key labels when `keys` was a mapping.
    if key_labels and key_groups is not None:
        dtplt += guides(x=_key_groups_guide(key_groups, width=key_labels_width))

    # ADD: layers
    dtplt += _THEME_DOTPLOT
    # after the theme preset, which replaces any earlier theme
    if key_labels and key_groups is not None:
        dtplt += _key_groups_theme(color=key_labels_bracket_color, size=key_labels_bracket_size)
    # BORDER: the panel border boxes the data area only (brackets and tree sit outside it)
    if rectangle:
        dtplt += theme(
            panel_border=element_rect(
                color=rectangle_color,
                size=rectangle_size * _GEOM_LINE_UNIT,
                **(rectangle_kwargs or {}),
            )
        )
    else:
        dtplt += theme(axis_line=element_line(color="#1f1f1f"))
    if dendrogram:
        dtplt += _dendrogram_line_theme(color=dendrogram_color, size=dendrogram_size)

    # SIZE: square cells; canvas fits the panel plus axis labels and legends
    dtplt = _fixed_cell_layout(
        dtplt,
        x_span=n_x,
        y_span=y_max_limit + 0.5,
        y_limits=[-0.5, y_max_limit],
        x_labels=x_keys,
        key_group_labels=list(key_groups) if key_labels and key_groups else [],
        y_labels=y_order_groups,
        legend_width=_LEGEND_WIDTH,
        legend_height=_LEGEND_HEIGHT,
        # The backend gives a legend at most half the canvas width and cuts the
        # keys of a wider one, so leave room for the longest legend title.
        minimum_width=2
        * (max(len(title) for title in legend_titles) * _CHARACTER_WIDTH + _MARGIN),
    )

    # HANDLE: interactive
    if interactive:
        dtplt += ggtb(size_zoomin=-1)

    return dtplt
