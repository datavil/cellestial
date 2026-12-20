from __future__ import annotations

__lazy_modules__ = ["anndata", "ggrust", "numpy"]

import re
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import polars as pl
from anndata import AnnData
from ggrust import (
    coord_fixed,
    element_line,
    ggsize,
    guide_axis_nested,
    kernel_density,
    key_range_manual,
    theme,
)
from ggrust.errors import SpecError

from cellestial.util import _warn
from cellestial.util.dendrogram import _GEOM_LINE_UNIT
from cellestial.util.errors import (
    DuplicateKeysError,
    InvalidArgumentError,
    InvalidArgumentTypeError,
    KeyNotFoundError,
    UnknownParameterError,
    _ranking_not_found_message,
    _unsupported_data_type,
)
from cellestial.util.utilities import _check_ranked_column

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ggrust.plot.core import FeatureSpec, PlotSpec


# ---------------------------------------------------------------------------
# heatmap.py helpers
# ---------------------------------------------------------------------------

_GROUP_BAR_RATIO = 0.02
_GROUP_BAR_GAP_RATIO = 0.025
_GROUP_BAR_GAP_MIN = 0.15


def _bin_within_groups(
    frame: pl.DataFrame,
    *,
    observation_id_column: str,
    group_by: str,
    keys: list[str],
    y_order_groups: list[str],
    max_rows: int,
) -> pl.DataFrame:
    """
    Collapse observations into at most `max_rows` virtual rows, within each group.

    Notes
    -----
    `frame` is wide, one row per observation and one column per key.
    Cells within a group are sorted by observation id and chunked into contiguous
    bins; each bin's expression value is the per-variable mean of its members.
    Group boundaries are preserved, so group bars/lines remain meaningful.
    Returns `frame` unchanged when the unique observation count fits in `max_rows`.
    """
    # Integer codes stand in for the observation ids and groups: dense ranks keep
    # the sort order and distinctness of the originals, at a fraction of the memory.
    observation_code = pl.col(observation_id_column).rank("dense").cast(pl.Int64)
    group_code = pl.col(group_by).rank("dense").cast(pl.Int64).fill_null(0)
    # Null groups never get bins, even when `y_order_groups` lists None.
    group_positions = {
        group: position for position, group in enumerate(y_order_groups) if group is not None
    }
    groups = frame.select(pl.col(group_by).unique()).select(
        group_code.alias("_group_code"),
        pl.col(group_by)
        .cast(pl.String)
        .replace_strict(group_positions, default=None, return_dtype=pl.Int64)
        .alias("_group_index"),
    )
    codes = frame.select(observation_code.alias("_obs_code"), group_code.alias("_group_code"))
    # Unique (observation, group) pairs, deduplicated as one packed integer.
    group_stride = groups.height + 1
    pairs = codes.select(
        (pl.col("_obs_code").fill_null(0) * group_stride + pl.col("_group_code"))
        .unique()
        .alias("_pair")
    ).select(
        (pl.col("_pair") // group_stride).alias("_obs_code"),
        (pl.col("_pair") % group_stride).alias("_group_code"),
    )
    obs_per_group = (
        pairs.group_by("_group_code", maintain_order=False)
        .agg(pl.len().alias("_n_cells"))
        .join(groups, on="_group_code")
    )
    total = int(obs_per_group["_n_cells"].sum())
    if total <= max_rows:
        return frame

    # Groups absent from `y_order_groups` (and null groups) count towards `total`
    # but get no bins.
    offsets_frame = (
        obs_per_group.drop_nulls("_group_index")
        .with_columns(
            pl.max_horizontal(
                pl.lit(1, dtype=pl.Int64),
                (pl.col("_n_cells") * max_rows / total).round().cast(pl.Int64),
            ).alias("_bin_count")
        )
        .sort("_group_index")
        .with_columns((pl.col("_bin_count").cum_sum() - pl.col("_bin_count")).alias("_bin_offset"))
        .select("_group_code", "_group_index", "_bin_count", "_n_cells", "_bin_offset")
    )

    obs_frame = (
        pairs.join(offsets_frame, on="_group_code")
        .sort(["_group_index", "_obs_code"])
        .with_columns(pl.int_range(pl.len()).over("_group_code").alias("_rank_in_group"))
        .select(
            "_obs_code",
            "_group_code",
            (
                (pl.col("_rank_in_group") * pl.col("_bin_count") // pl.col("_n_cells"))
                + pl.col("_bin_offset")
            ).alias("_bin"),
        )
    )

    # Join only the narrow integer columns; the wide frame is copied (gathered) only
    # when observations were dropped or repeated by the join.
    # Match on the group too: one observation id can appear in several groups.
    row_bins = codes.with_row_index("_row").join(
        obs_frame, on=["_obs_code", "_group_code"], maintain_order="left"
    )
    binned = frame.select(group_by, *keys)
    # Zero-padded names sort as text in bin order, so rows keep barcode order.
    name_width = len(str(int(offsets_frame["_bin_count"].sum()) - 1))
    rows = row_bins["_row"]
    if len(rows) != frame.height or rows.n_unique() != frame.height:
        binned = binned[rows]
    return (
        binned.with_columns(row_bins["_bin"])
        .group_by("_bin", group_by, maintain_order=False)
        .agg(pl.col(keys).mean())
        .select(
            pl.col("_bin").cast(pl.String).str.zfill(name_width).alias(observation_id_column),
            group_by,
            *keys,
        )
    )


def _scale_values(frame: pl.DataFrame, *, value_column: str, partition_key: str) -> pl.DataFrame:
    """Min-max scale `value_column` within partitions defined by `partition_key`."""
    value = pl.col(value_column)
    value_min = value.min().over(partition_key)
    value_max = value.max().over(partition_key)
    value_range = value_max - value_min
    return frame.with_columns(
        pl.when(value_range == 0)
        .then(0.0)
        .otherwise((value - value_min) / value_range)
        .alias(value_column)
    )


def _scale_wide_values(frame: pl.DataFrame, *, keys: list[str], scale_axis: int) -> pl.DataFrame:
    """Min-max scale `keys` per column (`scale_axis=0`) or per row (`scale_axis=1`)."""
    row_bounds = ["__cellestial_row_min", "__cellestial_row_max"]
    if scale_axis == 1:
        frame = frame.with_columns(
            pl.min_horizontal(keys).alias(row_bounds[0]),
            pl.max_horizontal(keys).alias(row_bounds[1]),
        )
    scaled = []
    for key in keys:
        value = pl.col(key)
        value_min = value.min() if scale_axis == 0 else pl.col(row_bounds[0])
        value_max = value.max() if scale_axis == 0 else pl.col(row_bounds[1])
        value_range = value_max - value_min
        # Nulls stay null so they are dropped after unpivoting.
        scaled.append(
            pl.when(value.is_not_null() & (value_range == 0))
            .then(0.0)
            .otherwise((value - value_min) / value_range)
            .alias(key)
        )
    return frame.with_columns(scaled).drop(row_bounds, strict=False)


def _sort_integer_like_groups(frame: pl.DataFrame, *, group_by: str) -> pl.DataFrame:
    """
    Sort rows by `group_by` numerically when every group label is integer-like.

    Notes
    -----
    Labels such as cluster ids ("0", "1", "10") otherwise keep their stored
    order. The sort is descending so the smallest label lands on top of the
    y axis, and stable so row order within a group is kept. The categories keep
    counting upward, so a group gets the same color as in the other plots.
    """
    numeric_group_by = "__cellestial_group_by_numeric"
    frame = frame.with_columns(
        pl.col(group_by).cast(pl.String).cast(pl.Int64, strict=False).alias(numeric_group_by)
    )
    if frame[numeric_group_by].null_count() == 0:
        frame = frame.sort(numeric_group_by, descending=True, maintain_order=True)
        if not isinstance(frame[group_by].dtype, pl.Enum):
            labels = frame[group_by].cast(pl.String)
            levels = labels.unique(maintain_order=True).reverse()
            frame = frame.with_columns(labels.cast(pl.Enum(levels)))
    return frame.drop(numeric_group_by)


def _group_bar_gap(n_x: int) -> float:
    """Return a stable visual gap between the heatmap and group bars."""
    return max(_GROUP_BAR_GAP_MIN, n_x * _GROUP_BAR_GAP_RATIO)


def _assign_positions(
    frame: pl.DataFrame,
    *,
    aggregate: bool,
    group_by: str,
    observation_id_column: str,
    variable_column: str,
    x_keys: list[str],
    y_order_groups: list[str],
) -> tuple[pl.DataFrame, pl.DataFrame | None, int, int, list[float]]:
    """
    Attach `_x`/`_y` to `frame` and compute layout metadata.

    Returns
    -------
    frame : pl.DataFrame
        Frame with `_x` and `_y` columns.
    cell_frame : pl.DataFrame | None
        Per-cell layout frame (None when aggregating).
    n_x : int
    n_y : int
    group_centers : list[float]
        Y center of each group, in `y_order_groups` order.
    """
    n_x = len(x_keys)
    x_positions = {k: i for i, k in enumerate(x_keys)}
    frame = frame.with_columns(
        pl.col(variable_column)
        .replace_strict(x_positions, return_dtype=pl.Float64)
        .alias("position_x")
    )

    if aggregate:
        n_y = len(y_order_groups)
        y_positions = {g: i for i, g in enumerate(y_order_groups)}
        frame = frame.with_columns(
            pl.col(group_by)
            .cast(pl.String)
            .replace_strict(y_positions, return_dtype=pl.Float64)
            .alias("position_y"),
        )
        return frame, None, n_x, n_y, [float(i) for i in range(n_y)]

    # Nonaggregate: one row per cell.
    group_index = {g: i for i, g in enumerate(y_order_groups)}
    cell_frame = (
        frame.select(observation_id_column, group_by)
        .unique()
        .with_columns(
            pl.col(group_by)
            .cast(pl.String)
            .replace_strict(group_index, return_dtype=pl.Int64)
            .alias("_group_index")
        )
        .sort(["_group_index", observation_id_column])
    )
    n_y = cell_frame.height
    cell_frame = cell_frame.with_columns(
        pl.int_range(pl.len()).cast(pl.Float64).alias("position_y")
    )
    # Match on the group too: one observation id can appear in several groups.
    frame = frame.join(
        cell_frame.select(observation_id_column, group_by, "position_y"),
        on=[observation_id_column, group_by],
    )
    centers_frame = (
        cell_frame.group_by(group_by, maintain_order=False)
        .agg(pl.col("position_y").mean().alias("_center"), pl.col("_group_index").first())
        .sort("_group_index")
    )
    return frame, cell_frame, n_x, n_y, centers_frame["_center"].to_list()


def _get_group_bar_frame(cell_frame: pl.DataFrame, *, group_by: str, n_x: int) -> pl.DataFrame:
    """Build the per-group colored bar frame drawn to the left of the heatmap."""
    bar_width = max(1.0, n_x * _GROUP_BAR_RATIO)
    bar_xend = -_group_bar_gap(n_x)
    bar_x = bar_xend - bar_width
    bar_x_mid = (bar_x + bar_xend) / 2
    bar_frame = (
        cell_frame.group_by(group_by, maintain_order=False)
        .agg(
            pl.col("position_y").min().alias("y_min"),
            pl.col("position_y").max().alias("y_max"),
            pl.col("_group_index").first(),
        )
        .sort("_group_index")
        .with_columns(pl.lit(bar_x_mid).alias("x"))
    )
    return bar_frame


def _get_group_lines_frame(
    cell_frame: pl.DataFrame | None,
    *,
    aggregate: bool,
    group_by: str,
    n_x: int,
    n_groups: int,
) -> pl.DataFrame:
    """Build the horizontal separator-line frame between groups."""
    if aggregate:
        line_ys = [i + 0.5 for i in range(n_groups - 1)]
    else:
        assert cell_frame is not None
        boundaries = (
            cell_frame.group_by(group_by, maintain_order=False)
            .agg(pl.col("position_y").max().alias("y_max"), pl.col("_group_index").first())
            .sort("_group_index")
            .head(n_groups - 1)["y_max"]
            .to_list()
        )
        line_ys = [y + 0.5 for y in boundaries]

    x_start = -0.5
    x_end = n_x - 0.5
    return pl.DataFrame(
        {
            "x": [x_start] * len(line_ys),
            "xend": [x_end] * len(line_ys),
            "y": line_ys,
            "yend": line_ys,
        }
    )


# ---------------------------------------------------------------------------
# key_groups helpers (formerly _key_groups.py)
# ---------------------------------------------------------------------------

# Label size is in the default text-size unit (~pt-like); used by tracksplot's
# hand-drawn brackets.
_ABS_LABEL_TEXT_SIZE_MAX = 6.0
_ABS_LABEL_TEXT_SIZE_MIN = 3.75
_ABS_LABEL_TEXT_SIZE_PER_KEY = 0.06
_ABS_LABEL_TEXT_SIZE_PER_EXTRA_CHAR = 0.08
_ABS_LABEL_TEXT_SIZE_CHAR_THRESHOLD = 16


def _resolve_key_groups(
    keys: Sequence[str] | Mapping[str, Sequence[str]],
    *,
    key_labels: bool = True,
) -> tuple[list[str], dict[str, list[str]] | None]:
    """
    Flatten `keys` if it is a mapping of group label to keys.

    Returns
    -------
    flat_keys : list[str]
        Concatenated list of keys preserving group order.
    groups : dict[str, list[str]] | None
        Group label to keys, or `None` when `keys` was already a flat sequence.

    Raises
    ------
    DuplicateKeysError
        If the same key appears more than once, in one group or across groups.
    """
    if not isinstance(keys, Mapping):
        flat_keys = list(keys)
        duplicates = sorted({key for key in flat_keys if flat_keys.count(key) > 1})
        if duplicates:
            msg = f"`keys` contains duplicates: {duplicates}. Pass each key once."
            raise DuplicateKeysError(msg)
        return flat_keys, None

    grouped_keys = cast("Mapping[str, Sequence[str]]", keys)
    groups: dict[str, list[str]] = {}
    for label, values in grouped_keys.items():
        if isinstance(values, str):
            msg = (
                f"Keys for group {label!r} must be a list of keys, got the string {values!r}. "
                f"Wrap it in a list: {{{label!r}: [{values!r}]}}."
            )
            raise InvalidArgumentTypeError(msg)
        groups[label] = list(values)
    flat: list[str] = []
    location: dict[str, str] = {}
    for label, values in groups.items():
        for key in values:
            if location.get(key) == label:
                msg = f"Key {key!r} appears more than once in group {label!r}. Pass each key once."
                raise DuplicateKeysError(msg)
            if key in location:
                msg = (
                    f"Key {key!r} appears in multiple groups: "
                    f"{location[key]!r} and {label!r}. "
                    "Each key must belong to a single group."
                )
                raise DuplicateKeysError(msg)
            location[key] = label
            flat.append(key)
    return flat, groups


def _label_size_absolute(groups: dict[str, list[str]], *, scale: float = 1.0) -> float:
    """Label size in absolute text units."""
    n_keys = sum(len(values) for values in groups.values())
    max_chars = max((len(label) for label in groups), default=0)
    extra_chars = max(0, max_chars - _ABS_LABEL_TEXT_SIZE_CHAR_THRESHOLD)
    size = max(
        _ABS_LABEL_TEXT_SIZE_MIN,
        min(
            _ABS_LABEL_TEXT_SIZE_MAX,
            _ABS_LABEL_TEXT_SIZE_MAX
            - _ABS_LABEL_TEXT_SIZE_PER_KEY * n_keys
            - _ABS_LABEL_TEXT_SIZE_PER_EXTRA_CHAR * extra_chars,
        ),
    )
    return max(_ABS_LABEL_TEXT_SIZE_MIN, size * scale)


def _key_groups_guide(groups: dict[str, list[str]], *, width: float) -> FeatureSpec:
    """
    Axis guide bracketing each key group, across the panel from the key labels.

    Notes
    -----
    Keys sit at continuous positions `0..n-1` in group order. A group spans its
    first to last key, extended by `width / 2` on each side.
    """
    starts: list[float] = []
    ends: list[float] = []
    position = 0
    for values in groups.values():
        starts.append(position - width / 2)
        ends.append(position + len(values) - 1 + width / 2)
        position += len(values)
    return guide_axis_nested(
        key_range_manual(starts, ends, list(groups)), bracket="square", side="opposite", angle=90
    )


def _key_groups_theme(*, color: str, size: float) -> FeatureSpec:
    """Style the key-group brackets; `size` stays in the geom line units of the former path layer."""
    return theme(legendry_bracket=element_line(color=color, size=size * _GEOM_LINE_UNIT))


def _reject_removed_key_label_text(geom_kwargs: dict[str, object], function: str) -> None:
    """
    Reject the removed `key_labels_text_size` and `key_labels_text_color`.

    Parameters
    ----------
    geom_kwargs : dict[str, object]
        Extra keyword arguments a plot forwards to its geom.
    function : str
        The public function name shown in the message.

    Raises
    ------
    UnknownParameterError
        If `geom_kwargs` holds either removed keyword.
    """
    for name in ("key_labels_text_size", "key_labels_text_color"):
        if name in geom_kwargs:
            msg = (
                f"`{name}` was removed from `{function}`: key-group names now take the "
                "key label style. Style both with `+ theme(axis_text_x=element_text(...))`."
            )
            raise UnknownParameterError(msg)


# ---------------------------------------------------------------------------
# Fixed-cell canvas sizing (dotplot, stacked_violin, matrixplot)
# ---------------------------------------------------------------------------

# Pixels. Every key x group cell has a fixed size and the canvas grows with the
# number of cells instead of stretching them.
_CELL_SIZE = 30
_CHARACTER_WIDTH = 7
_MARGIN = 20


# Pixels. A probe canvas this long never limits the panel along that side.
_PROBE_SPAN = 10_000  # the largest side `ggsize` accepts
# Pixels. The backend never makes the panel area narrower or shorter than this; it
# takes the room from the legend instead, which then gets clipped.
_PANEL_MIN_SIZE = 50
# The first clip rectangle of a rendered SVG is the panel.
_PANEL_CLIP_PATTERN = re.compile(
    r'<clipPath[^>]*><rect x="[-\d.]+" y="[-\d.]+" width="([\d.]+)" height="([\d.]+)"'
)


def _panel_size(plot: PlotSpec) -> tuple[float, float] | None:
    """Render `plot` to SVG and read its panel size in pixels; `None` if that fails."""
    try:
        with warnings.catch_warnings():
            # The user's own render reports the same warnings.
            warnings.simplefilter("ignore")
            svg = plot.to_svg()
    except Exception:  # the probe never breaks the plot; the user's own render reports errors
        return None
    match = _PANEL_CLIP_PATTERN.search(svg) if isinstance(svg, str) else None
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2))


def _fixed_cell_layout(
    plot: PlotSpec,
    *,
    x_span: float,
    y_span: float,
    y_limits: list[float],
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    legend_width: float,
    legend_height: float,
    cell_height_ratio: float = 1.0,
    minimum_width: float = 0,
    key_group_labels: Sequence[str] = (),
) -> PlotSpec:
    """
    Lock the cell aspect ratio and size the canvas so every cell is `_CELL_SIZE` wide.

    Notes
    -----
    `x_span` and `y_span` are the panel extents in data units. The room around the
    panel (axis labels, legends, dendrogram) is measured by rendering `plot` once
    with a very tall and once with a very wide canvas; when that fails it is
    estimated from the label lengths and `legend_width`. The canvas is never
    shorter than `legend_height`. The panel keeps at least `_PANEL_MIN_SIZE` pixels
    per side, so a single key or group gets wider cells instead of a clipped legend.
    `y_limits` are passed to the fixed coordinates, which replace any coordinates
    added before. The canvas is never narrower than `minimum_width`.
    `key_group_labels` are the rotated key-group names drawn above the panel.
    """
    panel_width = x_span * _CELL_SIZE
    panel_height = y_span * _CELL_SIZE * cell_height_ratio
    y_label_width = max(len(label) for label in y_labels) * _CHARACTER_WIDTH
    x_label_height = max(len(label) for label in x_labels) * _CHARACTER_WIDTH
    other_width = y_label_width + legend_width + _MARGIN
    other_height = x_label_height + _MARGIN
    if key_group_labels:
        # Rotated names above the panel, plus the bracket under them. Overestimated
        # (any theme font size) so the probe panel is never squeezed; the probes
        # then measure the real room.
        other_height += (
            max(len(label) for label in key_group_labels) * 2 * _CHARACTER_WIDTH + _MARGIN
        )
    plot += coord_fixed(ratio=cell_height_ratio, ylim=y_limits)
    # Probe panels get twice the minimum size so the backend never squeezes the legend.
    probe_width = min(other_width + max(panel_width, 2 * _PANEL_MIN_SIZE), _PROBE_SPAN)
    probe_height = min(other_height + max(panel_height, 2 * _PANEL_MIN_SIZE), _PROBE_SPAN)
    # Width-limited probe: the panel is as wide as the canvas leaves it.
    tall = _panel_size(plot + ggsize(probe_width, _PROBE_SPAN))
    # Height-limited probe: the panel is as tall as the canvas leaves it.
    wide = _panel_size(plot + ggsize(_PROBE_SPAN, probe_height))
    if tall is not None and wide is not None:
        other_width = probe_width - tall[0]
        other_height = probe_height - wide[1]
    width = max(other_width + max(panel_width, _PANEL_MIN_SIZE), minimum_width)
    height = max(other_height + max(panel_height, _PANEL_MIN_SIZE), legend_height)
    if key_group_labels and tall is not None and wide is not None:
        # Tall key-group names leave a short canvas, where a legend taller than the
        # panel takes more room than the probes measured: grow by what is missing.
        final = _panel_size(plot + ggsize(width, height))
        if final is not None and final[1] < panel_height - 1:
            height += panel_height - final[1]
    return plot + ggsize(width, height)


# ---------------------------------------------------------------------------
# rank_genes_groups helpers (formerly _rank_genes_groups.py)
# ---------------------------------------------------------------------------


def _check_markers_flag(markers: object) -> None:
    """Raise unless `markers` is a bool, pointing string values at `ranking_key`."""
    if isinstance(markers, (bool, np.bool_)):
        return
    if isinstance(markers, str):
        msg = (
            f"`markers` must be True or False, got the string {markers!r}. "
            f"To read a stored ranking by name, pass `markers=True, ranking_key={markers!r}`."
        )
        raise InvalidArgumentTypeError(msg)
    msg = f"`markers` must be True or False, got {type(markers).__name__}."
    raise InvalidArgumentTypeError(msg)


def _extract_rank_genes_groups(
    data: AnnData,
    *,
    ranking_key: str,
    n_genes: int,
    groups: Sequence[str] | None = None,
) -> tuple[dict[str, list[str]], str]:
    """
    Read top-N ranked genes per group from a precomputed rank result.

    Parameters
    ----------
    data : AnnData
        Source object that already contains a `rank_genes_groups` result.
    ranking_key : str
        The key under which the precomputed ranking is stored on `data`.
    n_genes : int
        Number of top genes to pull per group.
    groups : Sequence[str] | None, default=None
        Subset of groups to include in mapping order. `None` keeps all
        groups in their stored order.

    Returns
    -------
    keys : dict[str, list[str]]
        Mapping from group label to top-N gene names, ready to feed into
        `_resolve_key_groups`.
    group_by : str
        The categorical key used when `rank_genes_groups` was computed.
    """
    if n_genes < 1:
        msg = f"`n_genes` must be >= 1, got {n_genes}. Pass a positive integer."
        raise InvalidArgumentError(msg)

    if isinstance(data, AnnData):
        if ranking_key not in data.uns:
            msg = _ranking_not_found_message(ranking_key, list(data.uns))
            raise KeyNotFoundError(msg)

        record = data.uns[ranking_key]
        if "names" not in record or "params" not in record:
            msg = (
                f"The stored entry `{ranking_key}` is not a differential expression ranking "
                "(it has no gene names or parameters). Pass the name of a stored ranking as "
                "`ranking_key`, or compute a ranking first."
            )
            raise KeyNotFoundError(msg)

        names = record["names"]
        available_groups = list(names.dtype.names)

        if groups is None:
            selected = available_groups
        else:
            selected = list(groups)
            unknown = [group for group in selected if group not in available_groups]
            if unknown:
                msg = (
                    f"Groups {unknown!r} not found in the ranking `{ranking_key}`. "
                    f"Available: {available_groups!r}. Pass groups from that list."
                )
                raise KeyNotFoundError(msg)

        n_available = len(names)
        if n_genes > n_available:
            msg = (
                f"`n_genes={n_genes}` exceeds the {n_available} genes in the ranking "
                f"`{ranking_key}`. Pass `n_genes` <= {n_available}."
            )
            raise InvalidArgumentError(msg)

        # A ranking of more genes than the data holds (e.g. computed before the
        # genes were subset) names genes that cannot be plotted; skip those and
        # take the top `n_genes` among the rest. A holder of a ranking alone (as
        # for an Atlas, which ranks its own genes) has no genes to check against.
        variable_names = set(data.var_names) if data.n_vars else None
        missing: list[str] = []
        keys: dict[str, list[str]] = {}
        seen: dict[str, str] = {}
        dropped: list[tuple[str, str, str]] = []
        for group in selected:
            present: list[str] = []
            for gene in names[group]:
                if len(present) == n_genes:
                    break
                if variable_names is None or str(gene) in variable_names:
                    present.append(str(gene))
                else:
                    missing.append(str(gene))
            group_keys: list[str] = []
            for gene_name in present:
                if gene_name in seen:
                    dropped.append((gene_name, seen[gene_name], group))
                    continue
                seen[gene_name] = group
                group_keys.append(gene_name)
            keys[group] = group_keys

        if missing:
            unique_missing = list(dict.fromkeys(missing))
            examples = ", ".join(repr(gene) for gene in unique_missing[:3])
            suffix = f" and {len(unique_missing) - 3} more" if len(unique_missing) > 3 else ""
            _warn(
                f"Skipped ranked genes that the data does not hold ({examples}{suffix}); "
                f"the ranking `{ranking_key}` was likely computed on more genes than the "
                "data keeps. Recompute it on the genes of the data to plot the top "
                "`n_genes` of the full ranking."
            )

        if dropped:
            examples = ", ".join(
                f"{gene!r} (kept in {first!r}, dropped from {later!r})"
                for gene, first, later in dropped[:3]
            )
            suffix = f" and {len(dropped) - 3} more" if len(dropped) > 3 else ""
            _warn(
                "Some genes ranked highly in multiple groups; "
                "keeping the first occurrence and dropping the rest "
                f"({examples}{suffix}). "
                "Increase `n_genes`, restrict `groups`, "
                "or pass an explicit `keys` mapping to control this."
            )

        params = record["params"]
        stored_group_by = params.get("groupby")
        if stored_group_by is None:
            msg = (
                f"The ranking `{ranking_key}` does not record the column it grouped by, "
                "so `group_by` cannot be inferred. Recompute the ranking for a grouping column."
            )
            raise KeyNotFoundError(msg)

        return keys, str(stored_group_by)

    raise _unsupported_data_type(data, AnnData)


def _resolve_rank_genes_groups_args(
    data: AnnData,
    *,
    ranking_key: str,
    n_genes: int,
    groups: Sequence[str] | None,
    keys: object,
    group_by: str | None,
) -> tuple[dict[str, list[str]], str]:
    """
    Validate caller inputs and return the resolved `keys` and `group_by`.

    Notes
    -----
    Raises if `keys` is also supplied, or if a caller-provided `group_by`
    disagrees with the value stored in `adata.uns[...]['params']['groupby']`.
    """
    if keys is not None:
        msg = (
            "`keys` must be omitted when `markers=True`; "
            "genes are derived from the stored ranking. "
            "Remove `keys`, or set `markers=False` to pass genes yourself."
        )
        raise InvalidArgumentError(msg)

    resolved_keys, stored_group_by = _extract_rank_genes_groups(
        data,
        ranking_key=ranking_key,
        n_genes=n_genes,
        groups=groups,
    )

    _check_ranked_column(group_by, stored_group_by, ranking_key=ranking_key)

    return resolved_keys, stored_group_by


# ---------------------------------------------------------------------------
# stacked_violin.py helper
# ---------------------------------------------------------------------------


def _compute_violin_polygons(
    frame: pl.DataFrame,
    *,
    variable_column: str,
    value_column: str,
    group_by: str,
    x_keys: list[str],
    y_order_groups: list[str],
    n_points: int,
    scale: Literal["area", "count", "width"],
    width_scale: float,
    height_scale: float,
    aggregate: Literal["mean", "median"],
    aggregate_column: str,
    kde_max_samples: int | None = None,
) -> pl.DataFrame:
    """
    Build a polygon-vertex frame for one violin per (variable, group) cell.

    Notes
    -----
    Each violin is centered at `(x=variable_index, y=group_index)` with value
    mapped to local y inside the row band and density mapped to local x around
    the column position.
    """
    var_stats = frame.group_by(variable_column).agg(
        pl.col(value_column).min().alias("_vmin"),
        pl.col(value_column).max().alias("_vmax"),
    )
    var_range = {
        row[variable_column]: (row["_vmin"], row["_vmax"])
        for row in var_stats.iter_rows(named=True)
    }

    rows: list[dict] = []
    polygon_id = 0
    half_height = height_scale / 2
    half_width_max = width_scale / 2
    # Deterministic subsample per (variable, group) before KDE.
    rng = np.random.default_rng(0) if kde_max_samples is not None else None

    # Split once into (variable, group) cells instead of filtering per cell;
    # `maintain_order` keeps row order, so subsampling picks the same values.
    group_column = "_violin_group"
    cell_frames = (
        frame.select(
            pl.col(variable_column),
            pl.col(group_by).cast(pl.String).alias(group_column),
            pl.col(value_column),
        )
        .drop_nulls(value_column)
        .partition_by([variable_column, group_column], as_dict=True, maintain_order=True)
    )

    for x_index, var_key in enumerate(x_keys):
        if var_key not in var_range:
            continue
        var_min, var_max = var_range[var_key]
        if var_min is None or var_max is None:
            continue
        value_span = var_max - var_min

        kde_results: dict[str, tuple[int, np.ndarray, np.ndarray, int, float]] = {}

        for y_index, group_key in enumerate(y_order_groups):
            cell_frame = cell_frames.get((var_key, group_key))
            if cell_frame is None:
                continue
            group_values = cell_frame[value_column].to_numpy()
            aggregated_value = (
                float(np.median(group_values))
                if aggregate == "median"
                else float(group_values.mean())
            )
            if group_values.std() == 0:
                # No density to estimate: draw a flat line at the value, full width.
                value_fraction = (group_values[0] - var_min) / value_span if value_span else 0.0
                y_flat = (y_index - half_height) + value_fraction * height_scale
                for px in (x_index + half_width_max, x_index - half_width_max):
                    rows.append(
                        {
                            "polygon_id": polygon_id,
                            "x": px,
                            "y": y_flat,
                            variable_column: var_key,
                            group_by: group_key,
                            aggregate_column: aggregated_value,
                        }
                    )
                polygon_id += 1
                continue
            if (
                rng is not None
                and kde_max_samples is not None
                and len(group_values) > kde_max_samples
            ):
                kde_input = group_values[
                    rng.choice(len(group_values), size=kde_max_samples, replace=False)
                ]
            else:
                kde_input = group_values
            grid = np.linspace(var_min, var_max, n_points)
            try:
                # ggrust's port of scipy's 1D gaussian_kde (Scott's bandwidth).
                density = kernel_density(kde_input, grid)["density"].to_numpy()
            except SpecError:
                _warn(
                    f"Skipping the violin of {var_key!r} in group {group_key!r}: "
                    "its values are too uniform to estimate a density."
                )
                continue
            kde_results[group_key] = (
                y_index,
                grid,
                density,
                len(group_values),
                aggregated_value,
            )

        if not kde_results:
            continue

        if scale == "width":
            normalizers = {gk: float(d.max()) for gk, (_, _, d, _, _) in kde_results.items()}
        elif scale == "count":
            global_max = max(float((d * n).max()) for _, _, d, n, _ in kde_results.values())
            normalizers = dict.fromkeys(kde_results, global_max)
        elif scale == "area":
            global_max = max(float(d.max()) for _, _, d, _, _ in kde_results.values())
            normalizers = dict.fromkeys(kde_results, global_max)
        else:
            msg = f"`scale` must be one of 'area', 'count', 'width', got {scale!r}. Pick one of those."
            raise InvalidArgumentError(msg)

        for group_key, (
            y_index,
            grid,
            density,
            n_observations,
            aggregated_value,
        ) in kde_results.items():
            if scale == "count":
                density = density * n_observations
            normalizer = normalizers[group_key]
            if normalizer <= 0:
                continue

            half_width = (density / normalizer) * half_width_max
            y_local = (y_index - half_height) + (grid - var_min) / value_span * height_scale
            x_left = x_index - half_width
            x_right = x_index + half_width
            poly_x = np.concatenate([x_right, x_left[::-1]])
            poly_y = np.concatenate([y_local, y_local[::-1]])

            for px, py in zip(poly_x.tolist(), poly_y.tolist(), strict=True):
                rows.append(
                    {
                        "polygon_id": polygon_id,
                        "x": px,
                        "y": py,
                        variable_column: var_key,
                        group_by: group_key,
                        aggregate_column: aggregated_value,
                    }
                )
            polygon_id += 1

    if not rows:
        schema = {
            "polygon_id": pl.Int64,
            "x": pl.Float64,
            "y": pl.Float64,
            variable_column: pl.String,
            group_by: pl.String,
            aggregate_column: pl.Float64,
        }
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows)
