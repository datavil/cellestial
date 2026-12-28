from __future__ import annotations

__lazy_modules__ = ["anndata", "ggrust", "mudata"]

from collections.abc import Mapping
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal, cast

import polars as pl
from anndata import AnnData
from ggrust import (
    aes,
    coord_cartesian,
    element_blank,
    element_text,
    geom_raster,
    geom_segment,
    geom_tile,
    geom_xsideline,
    geom_xsidepoint,
    geom_xsidetext,
    geom_xsidetile,
    geom_ysideline,
    geom_ysidepoint,
    geom_ysidetext,
    geom_ysidetile,
    ggplot,
    ggside,
    ggtb,
    guide_axis_dendro,
    guide_axis_mark,
    guides,
    new_scale_fill,
    scale_fill_brewer,
    scale_fill_gradient,
    scale_fill_gradientn,
    scale_fill_manual,
    scale_x_continuous,
    scale_x_dendro,
    scale_xsidey_continuous,
    scale_xsidey_discrete,
    scale_y_continuous,
    scale_y_dendro,
    scale_ysidex_continuous,
    scale_ysidex_discrete,
    theme,
)
from mudata import MuData

from cellestial.frames import build_frame
from cellestial.single.heatmap.utilities import _resolve_key_groups, _scale_values
from cellestial.themes import _THEME_HEATMAP
from cellestial.util import _check_dendrogram_groups, _fill_gradient, _warn
from cellestial.util.dendrogram import _dendrogram_line_theme, _get_dendrogram_tree
from cellestial.util.errors import (
    InvalidArgumentError,
    UnknownParameterError,
    _did_you_mean,
    _unsupported_data_type,
)
from cellestial.util.utilities import (
    _categorical_scale,
    _dendrogram_source,
    _is_atlas,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cytoplex import Atlas
    from ggrust.plot.core import FeatureSpec, PlotSpec

    AnnotationColors = Mapping[str, str] | Sequence[str]

# Depth of the `group_labels` brackets, relative to the heatmap.
_BRACKET_WIDTH = 0.03


# Palettes cycled across annotation tracks so each gets a distinct one: that of the
# embedding plots (`None`), then ColorBrewer's. Qualitative palettes come first
# (better for categorical tracks), then diverging.
_TRACK_PALETTES = (
    None,
    "Set2",
    "Set3",
    "Spectral",
    "Accent",
    "Dark2",
    "Paired",
    "Pastel1",
    "Pastel2",
    "BrBG",
    "PiYG",
    "PRGn",
    "PuOr",
    "RdBu",
    "RdGy",
    "RdYlBu",
    "RdYlGn",
)

# A track tile reaches at least this share (one in so many) of its band under the next tiles.
_TRACK_REACHES = 100

# Default share of the heatmap one annotation track takes. Tracks above or below it
# are thicker when titled: their names are stacked, one line of text per track.
_TRACK_SHARE = 0.025
_TITLED_TRACK_SHARE = 0.06

# Legend sizing. Each title sits above its keys, left-aligned: beside them it touches
# the color bar and takes the width the legends need to share a row.
_LEGEND_THEME = theme(
    legend_key_size=10,
    legend_text=element_text(size=9),
    legend_title=element_text(size=10, hjust=0),
    legend_title_position="top",
    legend_spacing_x=20,
    legend_spacing_y=4,
    legend_key_spacing_x=5,
)


def _as_list(keys: str | Sequence[str] | None) -> list[str]:
    """Normalize a single key, a sequence of keys, or `None` into a list."""
    if keys is None:
        return []
    if isinstance(keys, str):
        return [keys]
    return list(keys)


def _as_layers(layers: FeatureSpec | Sequence[FeatureSpec] | None) -> list[FeatureSpec]:
    """Normalize a single layer, a sequence of layers, or `None` into a list."""
    if layers is None:
        return []
    if isinstance(layers, (list, tuple)):
        return list(layers)
    return [layers]  # ty:ignore[invalid-explicit-return]


def _apply_layers(plot: PlotSpec, layers: Sequence[FeatureSpec]) -> PlotSpec:
    """Append each layer to `plot`, returning the extended spec."""
    for layer in layers:
        plot = plot + layer
    return plot


def _order_observations(
    frame: pl.DataFrame, *, group_by: str | None, group_order: list[str] | None = None
) -> tuple[pl.DataFrame, list[str] | None]:
    """
    Sort rows into contiguous `group_by` blocks.

    Notes
    -----
    Returns the sorted frame and the group order (first group ends up at the
    top of the heatmap). When `group_by` is `None` the frame is returned in its
    original order with no group order. An explicit `group_order` (e.g. from a
    dendrogram) is used as-is; otherwise groups keep their first-appearance order.
    """
    if group_by is None:
        return frame, None
    if group_order is None:
        group_order = (
            frame.select(group_by).unique(maintain_order=True)[group_by].cast(pl.String).to_list()
        )
    rank = {group: index for index, group in enumerate(group_order)}
    ordered = (
        frame.with_columns(pl.col(group_by).cast(pl.String).replace_strict(rank).alias("_rank"))
        .sort("_rank", maintain_order=True)
        .drop("_rank")
    )
    return ordered, group_order


def _bin_observations(
    frame: pl.DataFrame, *, group_by: str | None, max_rows: int | None
) -> pl.DataFrame:
    """
    Collapse rows into at most ~`max_rows` virtual rows.

    Notes
    -----
    Bins are allocated per group proportionally to group size (at least one bin
    per group), mirroring the heatmap's `_bin_within_groups`, so group
    boundaries are preserved and the total stays near `max_rows`. Numeric columns
    are averaged within a bin; categorical columns take their most frequent value.
    Returns the frame unchanged when it already fits in `max_rows`.
    """
    n_rows = frame.height
    if max_rows is None or n_rows <= max_rows:
        return frame

    def _aggregations(columns: list[str]) -> list[pl.Expr]:
        return [
            (
                pl.col(column).mean()
                if frame.schema[column].is_numeric()
                # sorted so a tie for the most frequent value is settled the same way
                else pl.col(column).mode().sort().first()
            ).alias(column)
            for column in columns
        ]

    if group_by is None:
        return (
            frame.with_row_index("_rank")
            .with_columns((pl.col("_rank") * max_rows // n_rows).alias("_bin"))
            .group_by("_bin", maintain_order=True)
            .agg(_aggregations(frame.columns))
            .sort("_bin")
            .drop("_bin")
        )

    # Per-group bin allocation, matching heatmap's `_bin_within_groups` formula.
    group_meta = (
        frame.group_by(group_by, maintain_order=True)
        .agg(pl.len().alias("_n_cells"))
        .with_columns(
            pl.max_horizontal(
                pl.lit(1, dtype=pl.Int64),
                (pl.col("_n_cells") * max_rows / n_rows).round().cast(pl.Int64),
            ).alias("_bin_count")
        )
        .with_columns((pl.col("_bin_count").cum_sum() - pl.col("_bin_count")).alias("_bin_offset"))
    )
    value_columns = [column for column in frame.columns if column != group_by]
    return (
        frame.with_columns(pl.int_range(pl.len()).over(group_by).alias("_rank_in_group"))
        .join(group_meta, on=group_by)
        .with_columns(
            (
                (pl.col("_rank_in_group") * pl.col("_bin_count") // pl.col("_n_cells"))
                + pl.col("_bin_offset")
            ).alias("_bin")
        )
        .group_by("_bin", group_by, maintain_order=True)
        .agg(_aggregations(value_columns))
        .sort("_bin")
        .drop("_bin")
    )


def _assign_position_y(frame: pl.DataFrame, *, descending: bool) -> pl.DataFrame:
    """
    Attach `position_y`, the observation index of each row.

    Notes
    -----
    `descending` places the first row at the highest position (the top of an
    upright heatmap); otherwise the first row sits at position 0 (the left of a
    transposed heatmap).
    """
    n_rows = frame.height
    position = n_rows - 1 - pl.col("_row") if descending else pl.col("_row")
    return frame.with_row_index("_row").with_columns(position.alias("position_y")).drop("_row")


def _run_boundaries(labels: Sequence) -> list[int]:
    """Indices where `labels` changes value: each starts a new contiguous run."""
    return [index for index in range(1, len(labels)) if labels[index] != labels[index - 1]]


def _annotation_scale(
    series: pl.Series, colors: AnnotationColors | None, palette: str | None, *, legend: bool
) -> FeatureSpec:
    """
    Resolve the fill scale for one annotation track.

    Notes
    -----
    `colors` may be a category -> color mapping, a list of colors, or `None`.
    Numeric tracks default to a gray gradient; categorical tracks default to the
    track's assigned ColorBrewer `palette`, or to the colors of the embedding
    plots when it is `None`. Without `legend` the scale draws no
    legend.
    """
    numeric = series.dtype.is_numeric()
    guide: dict[str, Any] = {} if legend else {"guide": "none"}
    if colors is None:
        if numeric:
            return scale_fill_gradient(low="#f0f0f0", high="#1a1a1a", name=series.name, **guide)
        if series.null_count() == len(series):
            # no category to color, but a scale needs a color
            return scale_fill_manual(values=["gray"], name=series.name, **guide)
        if palette is None:
            return _categorical_scale(series, "fill", name=series.name, **guide)
        return scale_fill_brewer(palette=palette, name=series.name, **guide)
    if isinstance(colors, Mapping):
        if numeric:
            msg = (
                f"Annotation track {series.name!r} is numeric, so a category -> color "
                "mapping in `annotation_colors` cannot color it. Pass a list of colors "
                "for a gradient instead, e.g. ['#f0f0f0', '#1a1a1a']."
            )
            raise InvalidArgumentError(msg)
        return scale_fill_manual(values=dict(colors), name=series.name, **guide)
    colors = list(colors)
    if numeric:
        if len(colors) == 2:
            return scale_fill_gradient(low=colors[0], high=colors[1], name=series.name, **guide)
        return scale_fill_gradientn(colors=colors, name=series.name, **guide)
    return scale_fill_manual(values=colors, name=series.name, **guide)


def _appearance_order(series: pl.Series) -> list[str]:
    """Return the distinct values of `series` as text, in order of appearance."""
    return series.drop_nulls().unique(maintain_order=True).cast(pl.String).to_list()


def _track_layers(
    frame: pl.DataFrame,
    annotations: Sequence[str],
    *,
    shared: str,
    band: Literal["x", "y"],
    far: bool,
    colors: Mapping[str, AnnotationColors],
    palette_of: Mapping[str, str | None],
    titles: bool,
    titles_below: bool,
    legend: bool,
) -> list[FeatureSpec]:
    """
    Build one band's annotation tracks, each with its own fill scale.

    Notes
    -----
    `frame` holds the band's position column `shared` (along the heatmap axis) and
    the annotation columns. Each track is a level of the band's discrete cross
    axis, named after its column. The first listed is the outermost, so on a
    `far` band (right or top, where the cross axis grows away from the heatmap)
    the level order is reversed. Without `titles` the band axis has no breaks,
    so the track names take no room. `titles_below` puts a y band's names
    below it instead of above (an x band's sit on its right either way).
    Without `legend` the tracks draw no
    legends. Every tile but the last reaches under the next ones, which are drawn
    over it: tiles that only touch blend with the background along their edges, and
    tracks of many cells turn paler than their legend. The reach grows with the
    number of tiles, so that it spans a few pixels when a tile is thinner than one.
    """
    side_tile, position, extent = (
        (geom_xsidetile, "x", "width") if band == "x" else (geom_ysidetile, "y", "height")
    )
    following = pl.len().cast(pl.Float64) - 1 - pl.int_range(pl.len())
    reach = pl.min_horizontal(following, pl.lit(max(1.0, frame.height / _TRACK_REACHES)))
    # Sorting the tiles must not change the colors, given in order of appearance.
    levels = [
        pl.col(name).cast(pl.String).cast(pl.Enum(_appearance_order(frame[name])))
        for name in annotations
        if frame.schema[name] in (pl.String, pl.Boolean)
    ]
    tiles = (
        frame.with_columns(levels)
        .sort(shared)
        .with_columns(
            (pl.col(shared) + reach / 2).alias(f"{shared}_center"),
            (1 + reach).alias(f"{shared}_extent"),
        )
    )
    layers: list[FeatureSpec] = []
    for annotation in annotations:
        layers.append(new_scale_fill())
        tile_mapping = aes(
            **{position: f"{shared}_center", extent: f"{shared}_extent", "fill": annotation}
        )
        # the tooltip names the track's value only, not the tile's extent
        tile_options: dict[str, Any] = {f"{extent}_unit": "identity", "tooltips": [annotation]}
        layers.append(side_tile(tile_mapping, data=tiles, **tile_options))
        layers.append(
            _annotation_scale(
                frame[annotation],
                colors.get(annotation),
                palette_of[annotation],
                legend=legend,
            )
        )
    if annotations:
        limits = list(reversed(annotations)) if far else list(annotations)
        # Track names on the right of an x band, clear of the heatmap's y axis
        # labels, and on top of a y band: turned names at the bottom would make the
        # bottom axis area as tall as the longest name. Hidden names keep the band
        # axis on the main axes' sides, where its line joins theirs.
        names: dict[str, Any]
        if band == "x":
            names = {"position": "right"} if titles else {"breaks": []}
            layers.append(scale_xsidey_discrete(limits=limits, expand=[0, 0], **names))
        else:
            side = "bottom" if titles_below else "top"
            names = {"position": side} if titles else {"breaks": []}
            layers.append(scale_ysidex_discrete(limits=limits, expand=[0, 0], **names))
    return layers


def _bracket_layers(
    blocks: Sequence[tuple[float, float, str]],
    *,
    band: Literal["x", "y"],
    edge: float,
    depth: float,
    reach: float,
    kwargs: dict,
) -> list[FeatureSpec]:
    """
    Draw a pointed bracket and a text label beside each block of a side band.

    Notes
    -----
    `blocks` holds each block's `(start, end, text)` along the shared axis. A
    bracket's arms leave the block ends at cross position `edge`, meet in a
    tip `depth` cross units out (negative toward the left or bottom), and the
    text starts just past the tip. An invisible point `reach` cross units out
    widens the band to hold the text, which the text alone would not.
    """
    along, cross, segment, tips = [], [], [], []
    for index, (start, end, _) in enumerate(blocks):
        center = (start + end) / 2
        path = [(start, edge), (start, edge + depth / 2), (center, edge + depth)]
        path += [(end, edge + depth / 2), (end, edge)]
        for part, ((along_a, cross_a), (along_b, cross_b)) in enumerate(pairwise(path)):
            along += [float(along_a), float(along_b)]
            cross += [float(cross_a), float(cross_b)]
            segment += [4 * index + part] * 2
        tips.append(center)
    lines = pl.DataFrame({"along": along, "cross": cross, "segment": segment})
    labels = pl.DataFrame(
        {
            "along": [float(tip) for tip in tips],
            "cross": [float(edge + depth * 1.3)] * len(blocks),
            "text": [text for _, _, text in blocks],
        }
    )
    reach_point = pl.DataFrame({"along": [float(tips[0])], "cross": [float(edge + reach)]})
    outward = depth > 0
    if band == "x":
        side_line, side_text, side_point = geom_xsideline, geom_xsidetext, geom_xsidepoint
        positions = {"x": "along", "y": "cross"}
        justify = {"vjust": 0 if outward else 1}
    else:
        side_line, side_text, side_point = geom_ysideline, geom_ysidetext, geom_ysidepoint
        positions = {"x": "cross", "y": "along"}
        justify = {"hjust": 0 if outward else 1}
    return [
        side_line(
            aes(**positions, group="segment"),
            data=lines,
            inherit_aes=False,
            color="#1f1f1f",
            size=0.3,
        ),
        side_text(
            aes(**positions, label="text"),
            data=labels,
            inherit_aes=False,
            **{**justify, **kwargs},
        ),
        side_point(aes(**positions), data=reach_point, inherit_aes=False, alpha=0),
    ]


def _reject_removed_annotated_heatmap_keywords(geom_kwargs: dict[str, object]) -> None:
    """
    Reject the removed `track_titles` and `dendrogram_kwargs` before they reach the geom.

    Parameters
    ----------
    geom_kwargs : dict[str, object]
        Extra keyword arguments `annotated_heatmap` forwards to its geom.

    Raises
    ------
    UnknownParameterError
        If `geom_kwargs` holds `track_titles` or `dendrogram_kwargs`.
    """
    if "track_titles" in geom_kwargs:
        value = geom_kwargs["track_titles"]
        msg = (
            "`track_titles` was split into `row_track_titles` and `column_track_titles`; "
            f"pass `row_track_titles={value!r}, column_track_titles={value!r}`."
        )
        raise UnknownParameterError(msg)
    if "dendrogram_kwargs" in geom_kwargs:
        msg = (
            "`dendrogram_kwargs` was removed from `annotated_heatmap`: the tree is an axis "
            "guide now. Style it with `dendrogram_color` and `dendrogram_size`."
        )
        raise UnknownParameterError(msg)


def annotated_heatmap(
    data: AnnData | MuData | Atlas,
    keys: Sequence[str],
    group_by: str | None = None,
    *,
    variable_group_by: str | None = None,
    modality: str | None = None,
    column_annotations: str | Sequence[str] | None = None,
    row_annotations: str | Sequence[str] | None = None,
    annotation_colors: Mapping[str, AnnotationColors] | None = None,
    mapping: FeatureSpec | None = None,
    geom: Literal["raster", "tile"] = "raster",
    layers: FeatureSpec | Sequence[FeatureSpec] | None = None,
    layers_all: FeatureSpec | Sequence[FeatureSpec] | None = None,
    scale_axis: Literal[0, 1] | None = None,
    transpose: bool = False,
    dendrogram: bool = False,
    group_lines: bool = True,
    group_lines_color: str = "white",
    group_lines_size: float = 0.6,
    group_lines_kwargs: dict | None = None,
    group_titles: bool = False,
    dendrogram_color: str = "black",
    dendrogram_size: float = 0.5,
    dendrogram_key: str | None = None,
    column_annotation_height: float | None = None,
    row_annotation_width: float | None = None,
    column_annotation_position: Literal["top", "bottom"] = "top",
    row_annotation_position: Literal["left", "right"] = "left",
    row_track_titles: bool = False,
    column_track_titles: bool = False,
    key_labels: Sequence[str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    group_labels_width: float = 0.25,
    group_labels_kwargs: dict | None = None,
    color_low: str = "#2f6fe8",
    color_mid: str = "#ffffff",
    color_high: str = "#e23b3b",
    midpoint: Literal["mean", "median", "mid"] | float = "mid",
    max_rows: int | None = 1000,
    value_column: str = "value",
    variable_column: str = "variable",
    variable_id_column: str = "Variable",
    interactive: bool = False,
    legend: bool = True,
    annotation_legends: bool = True,
    **geom_kwargs,
) -> PlotSpec:
    """
    Annotated heatmap.

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        The single-cell data object.
    keys : Sequence[str]
        Variable keys to include, placed on the x-axis.
    variable_group_by : str | None, default=None
        Variable metadata key whose contiguous blocks (over `keys` in order) are
        separated by group lines, like `group_by` for observations. Drawn with
        the `group_lines_*` styling; needs `group_lines`.
    modality : str | None, default=None
        Which modality's stored analysis results to use when `dendrogram` is
        enabled. Required for a multimodal object holding more
        than one modality, and not accepted otherwise.
    group_by : str | None, default=None
        The observation key to group the rows by. When `None`, rows keep their
        original order and no group separators are drawn.
    column_annotations : str | Sequence[str] | None, default=None
        Variable metadata key(s) to draw as tracks above the heatmap.
    row_annotations : str | Sequence[str] | None, default=None
        Observation metadata key(s) to draw as tracks to the left of the heatmap.
    annotation_colors : Mapping[str, Mapping[str, str] | Sequence[str]] | None, default=None
        Per-track color overrides, keyed by annotation name. The value is either a
        category -> color mapping, or a list of colors (two colors define a
        gradient for numeric tracks). Tracks without an entry use the defaults: the
        track of `group_by`, or else the first one, has the colors of the embedding
        plots, and every other track a palette of its own.
    mapping : FeatureSpec | None, default=None
        Additional aesthetic mappings for the heatmap, the result of `aes()`.
    geom : {'raster', 'tile'}, default='raster'
        The geom to use for the heatmap cells. Use 'raster' for performance.
        Use 'tile' to enable tooltips.
    layers : FeatureSpec | Sequence[FeatureSpec] | None, default=None
        Extra lets-plot layers to add to the heatmap, such as a scale or theme; a
        single spec or a sequence of them. A `scale_fill_*` (e.g.
        `scale_fill_viridis()`) overrides the default value gradient.
    layers_all : FeatureSpec | Sequence[FeatureSpec] | None, default=None
        Extra lets-plot layers added after `layers`. The heatmap and its tracks
        are one plot, so this now acts as `layers`; kept for compatibility.
    scale_axis : {0, 1} | None, default=None
        Standardize values with min-max scaling. If 0, standardize each
        variable (column); if 1, standardize each observation (row).
    transpose : bool, default=False
        Swap the axes so observations run along the x-axis and the variable
        `keys` along the y-axis. Annotation tracks and the dendrogram move with
        their data: variable tracks to the left, observation tracks and the
        dendrogram above the heatmap.
    dendrogram : bool, default=False
        Whether to cluster the groups and draw a dendrogram beside the
        observation tracks, outermost in their side band.
        The clustering is computed if not already available. Requires `group_by`.
    group_lines : bool, default=True
        Whether to draw separator lines between `group_by` groups (and between
        `variable_group_by` blocks).
    group_lines_color : str, default='white'
        Color of the group separator lines.
    group_lines_size : float, default=0.6
        Size (thickness) of the group separator lines.
    group_lines_kwargs : dict | None, default=None
        Additional parameters for the group separator `geom_segment`.
    group_titles : bool, default=False
        Whether to name each `group_by` group beside its block, outside the
        annotation tracks (left of the heatmap, or above it under `transpose`).
        Requires `group_by`.
    dendrogram_color : str, default='black'
        Color of the dendrogram segments.
    dendrogram_size : float, default=0.5
        Size (thickness) of the dendrogram segments.
    dendrogram_key : str | None, default=None
        Specific key holding the precomputed dendrogram.
    column_annotation_height : float | None, default=None
        Height of each column annotation track, relative to the heatmap. `None`
        is 0.025, or 0.06 when the tracks are titled and lie above or below the
        heatmap, so that their names do not overlap.
    row_annotation_width : float | None, default=None
        Width of each row annotation track, relative to the heatmap. `None` is as
        for `column_annotation_height`.
    column_annotation_position : {'top', 'bottom'}, default='top'
        Which side of the heatmap the column (variable) tracks sit on. Under
        `transpose` this reflects to the left/right side (top to left, bottom
        to right).
    row_annotation_position : {'left', 'right'}, default='left'
        Which side of the heatmap the row (observation) tracks and the
        dendrogram sit on. Under `transpose` this reflects to the top/bottom
        side (left to top, right to bottom).
    row_track_titles : bool, default=False
        Whether to name the `row_annotations` tracks beside their band (left
        of the heatmap, or above it under `transpose`). Hidden by default,
        since the legends already name the tracks. A top or bottom band's
        names sit on its right, a left or right band's names above it.
    column_track_titles : bool, default=False
        Whether to name the `column_annotations` tracks beside their band
        (above the heatmap, or left of it under `transpose`), placed as for
        `row_track_titles`. With both set, a left or right band's names move
        below it, so the two bands' names never share a corner.
    key_labels : Sequence[str] | None, default=None
        Label only these `keys`, spread evenly along the key axis, with a
        leader line from each key's row (or column) to its label, as for gene
        callouts. The labels sit on the side opposite the column annotation
        tracks, and the lines in a margin of the heatmap panel on that side.
        The labels are the key axis labels, so a theme styles them (e.g.
        `theme(axis_text_y=element_text(face="italic"))` when transposed).
        `None` labels every key; an empty sequence labels none (hiding the
        key axis labels by theme would also hide the track titles on that
        axis).
    group_labels : Mapping[str, str] | None, default=None
        Text per `variable_group_by` block (e.g. its GO terms; a newline breaks
        lines), drawn beside the block outside the column annotation tracks,
        with a bracket spanning the block. Blocks without an entry get none.
        Requires `variable_group_by`.
    group_labels_width : float, default=0.25
        Width (or height) of the `group_labels` text area, relative to the
        heatmap. Text longer than this runs past the plot's edge.
    group_labels_kwargs : dict | None, default=None
        Additional parameters for the `group_labels` text layer, such as `size`.
    color_low : str, default='#2f6fe8'
        Color for low values in the heatmap gradient.
    color_mid : str, default='#ffffff'
        Color for mid values in the heatmap gradient.
    color_high : str, default='#e23b3b'
        Color for high values in the heatmap gradient.
    midpoint : {'mean', 'median', 'mid'} | float, default='mid'
        Midpoint for the heatmap color gradient.
    max_rows : int | None, default=1000
        Cap the number of plotted rows by averaging contiguous observations
        (within each group) into virtual bins. Numeric annotations are averaged
        and categorical annotations take their most frequent value per bin. Set
        to `None` to plot every observation.
    value_column : str, default='value'
        Name for the value column after unpivoting.
    variable_column : str, default='variable'
        Name for the variable column after unpivoting.
    variable_id_column : str, default='Variable'
        Name for the variables identifier column.
    interactive : bool, default=False
        Whether to make the heatmap panel interactive (zoom and pan).
    legend : bool, default=True
        Whether to show the legends for the heatmap and the annotation tracks.
    annotation_legends : bool, default=True
        Whether to show the annotation tracks' legends. Set to `False` to keep
        only the heatmap's color bar (with `legend`).
    **geom_kwargs
        Additional parameters for the heatmap geom layer.

    Returns
    -------
    PlotSpec
        The annotated heatmap, one plot with its tracks in side bands.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.
    DuplicateKeysError
        If a key appears more than once in `keys`.
    UnknownParameterError
        If the removed `track_titles` or `dendrogram_kwargs` is passed.
    DendrogramMismatchError
        If `dendrogram` is set and the dendrogram's groups differ from the groups
        in the data, or one must be computed for a grouping with categories that
        have no cells.
    InvalidArgumentError
        If `annotation_colors` gives a category -> color mapping for a numeric
        track, `dendrogram` is set without `group_by`, `key_labels` holds a name
        that is not in `keys`, `group_titles` is set without `group_by`, or
        `group_labels` is set without `variable_group_by` or names a block it does not have.

    Notes
    -----
    Rows are observations and columns are the variable `keys`. Variable tracks
    sit above the heatmap and observation tracks to its left, in ggside side
    bands that share the heatmap's axes (and its zoom, with `interactive`).
    Each track has its own fill scale (`new_scale_fill`) and legend, and is
    labelled on its band's axis.

    The `group_titles` are axis labels, so a theme styles them, e.g.
    `theme(axis_text_y=element_text(size=8))` (`axis_text_x` under `transpose`).
    The names of many small groups can overlap: enlarge the plot with `ggsize()`,
    or, without a dendrogram, spread them with leader lines by adding
    `guides(y=guide_axis_mark())` (`x` under `transpose`).

    When `dendrogram=True` and the requested dendrogram is absent from
    `data.uns`, plot construction computes it and stores the result in
    `data.uns`. This mutates the input `AnnData`. Precompute the dendrogram
    under `dendrogram_key` to avoid mutation during plotting. The groups are
    clustered by their mean PCA position, or by their mean expression when the
    data has at most 50 variables or no PCA.

    Examples
    --------
    .. jupyter-execute::

        import cellestial as cl

        data = cl.datasets.bone_marrow()
        markers = ["C1QA", "PSAP", "CD79A", "CD79B", "CST3", "LYZ"]

        cl.annotated_heatmap(
            data,
            keys=markers,
            group_by="cell_type_lvl1",
            column_annotations=["highly_variable"],
            row_annotations=["leiden", "pct_counts_mt"],
            scale_axis=0,
        )
    """
    if not isinstance(data, (AnnData, MuData)) and not _is_atlas(data):
        raise _unsupported_data_type(data, AnnData, MuData, "Atlas")

    _reject_removed_annotated_heatmap_keywords(geom_kwargs)
    keys, _ = _resolve_key_groups(list(keys))
    column_annotations = _as_list(column_annotations)
    row_annotations = _as_list(row_annotations)
    annotation_colors = annotation_colors or {}

    if dendrogram and group_by is None:
        msg = (
            "`group_by` is required when `dendrogram=True`. "
            "Pass the grouping column as `group_by`, or set `dendrogram=False`."
        )
        raise InvalidArgumentError(msg)
    if group_titles and group_by is None:
        msg = (
            "`group_by` is required when `group_titles=True`: the titles name its groups. "
            "Pass the grouping column as `group_by`, or set `group_titles=False`."
        )
        raise InvalidArgumentError(msg)
    if key_labels is not None:
        key_labels = list(key_labels)
        unknown = [label for label in key_labels if label not in keys]
        if unknown:
            msg = (
                f"`key_labels` names keys that are not in `keys`: {unknown}. "
                f"Pick labels from `keys`, or pass `[]` to label none. "
                f"{_did_you_mean(unknown, keys)}"
            ).strip()
            raise InvalidArgumentError(msg)

    # CLUSTER: a dendrogram dictates the group order; otherwise first-appearance.
    if dendrogram:
        assert group_by is not None  # guaranteed by the guard above
        tree = _get_dendrogram_tree(
            *_dendrogram_source(data, modality, group_by, use_key=dendrogram_key),
            use_key=dendrogram_key,
        )
        dendrogram_order = list(tree.ordered_labels)
    else:
        tree, dendrogram_order = None, None

    # BUILD: observation frame with expression and row metadata, order, then bin.
    metadata = [group_by, *row_annotations] if group_by is not None else list(row_annotations)
    observations = build_frame(
        data=data,
        variable_keys=keys,
        axis=0,
        observation_id_column=None,
        metadata_columns=list(dict.fromkeys(metadata)),
    )
    if group_by is not None:
        # Cells without a group have no block to sit in (and binning drops them).
        observations = observations.filter(pl.col(group_by).is_not_null())
    if dendrogram_order is not None:
        assert group_by is not None
        _check_dendrogram_groups(
            dendrogram_order,
            observations[group_by].cast(pl.String).unique().to_list(),
            group_by=group_by,
            require_all=True,
        )
    observations, group_order = _order_observations(
        observations, group_by=group_by, group_order=dendrogram_order
    )
    observations = _bin_observations(observations, group_by=group_by, max_rows=max_rows)
    # Transposed, the first observation sits at the left; upright, at the top.
    observations = _assign_position_y(observations, descending=not transpose)

    # BUILD: long-form heatmap frame on shared x / y positions. Transposed, the
    # first key sits at the top; upright, at the left.
    n_keys = len(keys)
    position_x = {
        key: (n_keys - 1 - index if transpose else index) for index, key in enumerate(keys)
    }
    frame = (
        observations.unpivot(
            on=keys,
            index="position_y",
            variable_name=variable_column,
            value_name=value_column,
        )
        .with_columns(pl.col(variable_column).replace_strict(position_x).alias("position_x"))
        .drop_nulls(value_column)
    )
    if scale_axis is not None:
        partition_key = variable_column if scale_axis == 0 else "position_y"
        frame = _scale_values(frame, value_column=value_column, partition_key=partition_key)

    n_observations = observations.height
    key_limits = (-0.5, n_keys - 0.5)
    observation_limits = (-0.5, n_observations - 0.5)
    mapping = mapping or aes()

    if "tooltips" in geom_kwargs and geom == "raster":
        _warn(
            "\nWarning: tooltips are not supported for 'raster' geom and will be ignored."
            "\nUse 'tile' geom to enable tooltips."
        )
        geom_kwargs.pop("tooltips")

    # Axis roles. `position_x` holds the variable-key index, `position_y` the
    # observation index; `transpose` swaps which is drawn on the visual x-axis.
    # The variable axis carries the tick labels; the observation axis has no breaks
    # (a theme blank would also hide the side band's track names on that axis).
    if transpose:
        heatmap_x, heatmap_y = "position_y", "position_x"
        key_scale = scale_y_continuous(
            breaks=[position_x[key] for key in keys],
            labels=keys,
            limits=list(key_limits),
            expand=[0, 0],
        )
        observation_scale = scale_x_continuous(
            breaks=[], limits=list(observation_limits), expand=[0, 0]
        )
    else:
        heatmap_x, heatmap_y = "position_x", "position_y"
        key_scale = scale_x_continuous(
            breaks=[position_x[key] for key in keys],
            labels=keys,
            limits=list(key_limits),
            expand=[0, 0],
        )
        observation_scale = scale_y_continuous(
            breaks=[], limits=list(observation_limits), expand=[0, 0]
        )

    # MAIN heatmap. `raster` renders the cells as one image (fast for many cells);
    # `tile` draws individual cells and supports tooltips. The plot maps only the
    # positions, which the side tracks inherit along the shared axis.
    aes_main = aes(fill=value_column, **mapping.as_dict())
    geom_layer = (
        geom_raster(aes_main, **geom_kwargs)
        if geom == "raster"
        else geom_tile(aes_main, **geom_kwargs)
    )
    plot = (
        ggplot(frame, aes(heatmap_x, heatmap_y))
        + geom_layer
        + _fill_gradient(
            frame[value_column],
            color_low=color_low,
            color_mid=color_mid,
            color_high=color_high,
            midpoint=midpoint,
        )
    )
    # Extra user layers, a single spec or a sequence, added before the tracks' new
    # fill scales so a `scale_fill_*` here overrides the default value gradient.
    plot = _apply_layers(plot, _as_layers(layers))
    plot = _apply_layers(plot, _as_layers(layers_all))

    # GROUP separator lines between contiguous blocks, spanning the variable axis.
    line_style: dict[str, Any] = {
        "inherit_aes": False,
        "color": group_lines_color,
        "size": group_lines_size,
        **(group_lines_kwargs or {}),
    }
    if group_lines and group_order is not None and len(group_order) > 1:
        assert group_by is not None
        starts = _run_boundaries(observations[group_by].to_list())
        boundaries = [
            start - 0.5 if transpose else n_observations - start - 0.5 for start in starts
        ]
        if transpose:
            lines = pl.DataFrame({"x": boundaries})
            plot += geom_segment(
                data=lines,
                mapping=aes(x="x", xend="x"),
                y=-0.5,
                yend=n_keys - 0.5,
                **line_style,
            )
        else:
            lines = pl.DataFrame({"y": boundaries})
            plot += geom_segment(
                data=lines,
                mapping=aes(y="y", yend="y"),
                x=-0.5,
                xend=n_keys - 0.5,
                **line_style,
            )

    # VARIABLE group separator lines between contiguous `variable_group_by` blocks,
    # spanning the observation axis.
    if group_labels is not None and variable_group_by is None:
        msg = (
            "`group_labels` needs `variable_group_by`: the labels name its blocks. "
            "Pass the variable metadata column as `variable_group_by`, or drop `group_labels`."
        )
        raise InvalidArgumentError(msg)
    key_groups: list[str] | None = None
    if variable_group_by is not None:
        variable_groups = build_frame(
            data=data,
            axis=1,
            variable_id_column=variable_id_column,
            metadata_columns=[variable_group_by],
        )
        group_of = dict(
            zip(
                variable_groups[variable_id_column],
                variable_groups[variable_group_by].cast(pl.String),
                strict=True,
            )
        )
        key_groups = [group_of[key] for key in keys]
    if group_lines and key_groups is not None:
        starts = _run_boundaries(key_groups)
        boundaries = [n_keys - start - 0.5 if transpose else start - 0.5 for start in starts]
        if starts and transpose:
            plot += geom_segment(
                data=pl.DataFrame({"y": boundaries}),
                mapping=aes(y="y", yend="y"),
                x=-0.5,
                xend=n_observations - 0.5,
                **line_style,
            )
        elif starts:
            plot += geom_segment(
                data=pl.DataFrame({"x": boundaries}),
                mapping=aes(x="x", xend="x"),
                y=-0.5,
                yend=n_observations - 0.5,
                **line_style,
            )

    # Resolve which side each annotation group sits on. `transpose` reflects the
    # requested position across the main diagonal (left<->top, right<->bottom),
    # since it swaps which axis is horizontal. A top/bottom side is the x side
    # band (sharing the x axis); a left/right side is the y side band.
    reflect: dict[str, Literal["left", "right", "top", "bottom"]] = {
        "left": "top",
        "right": "bottom",
        "top": "left",
        "bottom": "right",
    }
    observation_side = reflect[row_annotation_position] if transpose else row_annotation_position
    # GROUP TITLES: the labels of the observation axis, at the center of each block.
    if group_titles:
        assert group_by is not None  # guaranteed by the guard above
        centers = observations.group_by(pl.col(group_by).cast(pl.String)).agg(
            pl.col("position_y").mean()
        )
        observation_axis = scale_x_continuous if transpose else scale_y_continuous
        observation_scale = observation_axis(
            breaks=centers["position_y"].to_list(),
            labels=centers[group_by].to_list(),
            limits=list(observation_limits),
            expand=[0, 0],
            position=observation_side,
        )
    variable_side = (
        reflect[column_annotation_position] if transpose else column_annotation_position
    )

    # Assign each annotation track a distinct palette (cycled). The groups come first,
    # so they have the colors of the embedding plots.
    tracks = sorted([*row_annotations, *column_annotations], key=lambda name: name != group_by)
    palette_of = {
        name: _TRACK_PALETTES[index % len(_TRACK_PALETTES)] for index, name in enumerate(tracks)
    }

    # COLUMN annotation tracks (variable metadata), in the band along the variable axis.
    variable_band: Literal["x", "y"] = "x" if variable_side in ("top", "bottom") else "y"
    if column_annotation_height is None:
        titled = column_track_titles and variable_band == "x"
        column_annotation_height = _TITLED_TRACK_SHARE if titled else _TRACK_SHARE
    variable_layers: list[FeatureSpec] = []
    if column_annotations:
        variables = build_frame(
            data=data,
            axis=1,
            variable_id_column=variable_id_column,
            metadata_columns=column_annotations,
        ).filter(pl.col(variable_id_column).is_in(keys))
        variables = variables.with_columns(
            pl.col(variable_id_column).replace_strict(position_x).alias("position_x")
        ).select("position_x", *column_annotations)
        variable_layers = _track_layers(
            variables,
            column_annotations,
            shared="position_x",
            band=variable_band,
            far=variable_side in ("right", "top"),
            colors=annotation_colors,
            palette_of=palette_of,
            titles=column_track_titles,
            # a tree above or below the heatmap needs the names on the other side
            titles_below=(
                observation_side == "top" if dendrogram and transpose else row_track_titles
            ),
            legend=annotation_legends,
        )

    # ROW annotation tracks (observation metadata), in the band along the observation axis.
    observation_band: Literal["x", "y"] = "y" if variable_band == "x" else "x"
    if row_annotation_width is None:
        titled = row_track_titles and observation_band == "x"
        row_annotation_width = _TITLED_TRACK_SHARE if titled else _TRACK_SHARE
    observation_far = observation_side in ("right", "top")
    observation_layers = _track_layers(
        observations.select("position_y", *row_annotations),
        row_annotations,
        shared="position_y",
        band=observation_band,
        far=observation_far,
        colors=annotation_colors,
        palette_of=palette_of,
        titles=row_track_titles,
        titles_below=column_track_titles,
        legend=annotation_legends,
    )

    # DENDROGRAM (group clustering), outermost on the observation side: an axis
    # tree whose leaves each span their group's rows (one level per row).
    observation_thickness = row_annotation_width * len(row_annotations)
    if dendrogram:
        assert group_by is not None
        assert tree is not None
        rows = observations.select(
            pl.col(group_by).cast(pl.String), pl.col("position_y").cast(pl.String)
        )
        runs = {
            group: rows.filter(pl.col(group_by) == group)["position_y"].to_list()
            for group in tree.ordered_labels
        }
        dendro_axis = scale_x_dendro if transpose else scale_y_dendro
        # A tree on top leaves its axis below, where the names of a y band can go: ggrust
        # draws those beside the main axis unless they are asked to be on top.
        # Group titles lie between the tree and the tracks, so their axis stays on top.
        on_top = observation_side == "top" and not group_titles
        # Upright, the first group sits at the top: the tree runs top-down.
        observation_scale = dendro_axis(
            tree,
            # the levels are rows, so a group's title sits at its middle one
            breaks=[run[len(run) // 2] for run in runs.values()] if group_titles else [],
            labels=list(runs) if group_titles else None,
            expand=[0, 0],
            reverse=not transpose,
            position="bottom" if on_top else observation_side,
            leaf_levels=runs,
            guide=guide_axis_dendro(side="opposite" if on_top else "axis"),
        )
        plot += _dendrogram_line_theme(
            color=dendrogram_color, size=dendrogram_size, axis="x" if transpose else "y"
        )

    # GROUP LABELS: a bracket and text beside each labelled `variable_group_by`
    # block, outermost in the variable band.
    variable_thickness = column_annotation_height * len(column_annotations)
    if group_labels:
        assert key_groups is not None  # guaranteed by the guard above
        unknown = [group for group in group_labels if group not in key_groups]
        if unknown:
            msg = (
                f"`group_labels` names blocks that `variable_group_by={variable_group_by!r}` "
                f"does not have: {unknown}. Use its values as keys. "
                f"{_did_you_mean(unknown, list(dict.fromkeys(key_groups)))}"
            ).strip()
            raise InvalidArgumentError(msg)
        blocks = []
        for start, end in pairwise([0, *_run_boundaries(key_groups), n_keys]):
            if key_groups[start] in group_labels:
                block = [position_x[key] for key in keys[start:end]]
                blocks.append(
                    (min(block) - 0.5, max(block) + 0.5, group_labels[key_groups[start]])
                )
        variable_far = variable_side in ("right", "top")
        # Cross units are tracks, as for the dendrogram.
        depth = _BRACKET_WIDTH / column_annotation_height
        reach = (_BRACKET_WIDTH + group_labels_width) / column_annotation_height
        variable_layers += _bracket_layers(
            blocks,
            band=variable_band,
            edge=len(column_annotations) - 0.5 if variable_far else -0.5,
            depth=depth if variable_far else -depth,
            reach=reach if variable_far else -reach,
            kwargs=group_labels_kwargs or {},
        )
        variable_thickness += _BRACKET_WIDTH + group_labels_width
        if not column_annotations:
            # Without tracks to name, the band's axis would show the bracket's units.
            band_axis = (
                scale_xsidey_continuous if variable_band == "x" else scale_ysidex_continuous
            )
            variable_layers.append(band_axis(breaks=[]))

    # KEY LABELS: the chosen keys' axis labels, spread evenly with leader lines
    # (`guide_axis_mark`), on the side opposite the variable tracks.
    if key_labels == []:
        key_axis = scale_y_continuous if transpose else scale_x_continuous
        key_scale = key_axis(breaks=[], limits=list(key_limits), expand=[0, 0])
    elif key_labels:
        opposite: dict[str, Literal["left", "right", "top", "bottom"]] = {
            "left": "right",
            "right": "left",
            "top": "bottom",
            "bottom": "top",
        }
        key_axis = scale_y_continuous if transpose else scale_x_continuous
        key_scale = key_axis(
            breaks=[position_x[label] for label in key_labels],
            labels=key_labels,
            limits=list(key_limits),
            expand=[0, 0],
            position=opposite[variable_side],
        )
        plot += guides(**{"y" if transpose else "x": guide_axis_mark(spread="even")})

    # COMPOSE: both bands in one plot, each sized by its tracks (and the tree).
    thickness = {
        variable_band: variable_thickness,
        observation_band: observation_thickness,
    }
    plot = _apply_layers(plot, variable_layers + observation_layers)
    plot += (
        key_scale
        + observation_scale
        # `geom_raster` otherwise locks to square pixels (collapsing a few-column,
        # many-row heatmap); `coord_cartesian` frees the aspect.
        + coord_cartesian()
        + ggside(
            x_pos=cast(
                "Literal['top', 'bottom']",
                variable_side if variable_band == "x" else observation_side,
            ),
            y_pos=cast(
                "Literal['left', 'right']",
                variable_side if variable_band == "y" else observation_side,
            ),
        )
        + _THEME_HEATMAP
        + theme(
            ggside_panel_scale_x=thickness["x"] or None,
            ggside_panel_scale_y=thickness["y"] or None,
            # A panel border boxes the heatmap only, not the track bands.
            ggside_panel_border=element_blank(),
            ggside_axis_text=element_text(size=9),
            legend_position="bottom" if legend else "none",
            legend_box="horizontal",
            legend_direction="horizontal",
        )
        + _LEGEND_THEME
    )
    if group_titles:
        names = element_text(size=10)
        plot += theme(axis_text_x=names) if transpose else theme(axis_text_y=names)
    elif dendrogram and transpose:
        # An x axis without labels still keeps a line of text free, which would part
        # the tree from the tracks. The track names have an element of their own.
        names = element_text(size=9) if column_track_titles else element_blank()
        plot += theme(axis_text_x=element_blank(), ggside_axis_text_x=names)
    if interactive:
        plot += ggtb(size_zoomin=-1)
    return plot
