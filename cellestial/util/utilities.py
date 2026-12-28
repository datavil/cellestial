from __future__ import annotations

__lazy_modules__ = [
    "anndata",
    "ggrust",
    "ggrust.plot.core",
    "ggrust.plot.subplots",
    "mudata",
]

import inspect
import math
import re
import sys
import warnings
from collections.abc import Iterable, Sequence, Sized
from difflib import get_close_matches
from math import ceil, floor, isfinite, log10
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, cast, overload

import polars as pl
from anndata import AnnData
from ggrust import (
    guide_legend,
    guides,
    layer_tooltips,
    scale_color_continuous,
    scale_color_gradient2,
    scale_color_gradientn,
    scale_color_manual,
    scale_fill_continuous,
    scale_fill_gradient2,
    scale_fill_gradientn,
    scale_fill_manual,
)
from ggrust.plot.core import FeatureSpec
from mudata import MuData

from cellestial.util.errors import (
    CellestialWarning,
    EmptySelectionError,
    InvalidArgumentError,
    InvalidArgumentTypeError,
    KeyNotFoundError,
    UnknownParameterError,
    _did_you_mean,
)

if TYPE_CHECKING:
    from cytoplex import Atlas
    from spatialdata import SpatialData
    from typing_extensions import TypeIs

    from cellestial.frames._container import _Container

_PACKAGE_ROOT = str(Path(__file__).parents[1])


def _container(data: AnnData | MuData | Atlas) -> _Container:
    """
    Return the backend-agnostic container view for `data`.

    Notes
    -----
    The underlying module is imported on call rather than at module level.
    `cellestial.frames` imports `cellestial.util.errors`, which executes this
    package's `__init__` and so imports this module while
    `cellestial.frames._container` is still initialising.
    """
    from cellestial.frames._container import _container as _build_container

    return _build_container(data)


def _is_spatialdata(data: object) -> TypeGuard[SpatialData]:
    """
    Return whether `data` is a SpatialData object.

    Notes
    -----
    Importing spatialdata costs ~200 ms (dask, geopandas). A SpatialData object
    cannot exist unless its module is already imported, so the check reads
    `sys.modules` instead of importing it.
    """
    module = sys.modules.get("spatialdata")
    return module is not None and isinstance(data, module.SpatialData)


def _is_atlas(data: object) -> TypeIs[Atlas]:
    """
    Return whether `data` is a cytoplex Atlas.

    Notes
    -----
    cytoplex is optional. An Atlas cannot exist unless its module is already
    imported, so the check reads `sys.modules` instead of importing it.
    cytoplex before 0.2 does not export the class and is not supported.
    """
    atlas = getattr(sys.modules.get("cytoplex"), "Atlas", None)
    return atlas is not None and isinstance(data, atlas)


@overload
def _modality_source(
    data: AnnData | MuData | Atlas, modality: str | None, group_by: str
) -> tuple[AnnData, str]: ...


@overload
def _modality_source(
    data: AnnData | MuData | Atlas, modality: str | None, group_by: None = None
) -> tuple[AnnData, None]: ...


def _modality_source(
    data: AnnData | MuData | Atlas, modality: str | None, group_by: str | None = None
) -> tuple[AnnData, str | None]:
    """
    Return the data object holding stored results, and `group_by` as it names it.

    Notes
    -----
    Stored results (rankings, dendrograms) live in a single modality, while
    `group_by` names a container-level column, so the column is translated to
    the name that modality uses.
    """
    container = _container(data)
    holder = container.select_modality(modality)
    if group_by is None:
        return holder, None
    return holder, container.modality_column(modality, group_by)


def _ranking_source(
    data: AnnData | MuData | Atlas,
    modality: str | None,
    group_by: str | None,
    *,
    ranking_key: str,
) -> tuple[AnnData, str | None]:
    """
    Return the data object holding a ranking, and `group_by` as it names it.

    Notes
    -----
    An Atlas stores no ranking, so the genes are ranked by `group_by` here.
    """
    if _is_atlas(data):
        from cellestial.frames._container import _AtlasContainer

        return _AtlasContainer(data).ranking(
            group_by, modality=modality, ranking_key=ranking_key
        ), group_by
    return _modality_source(data, modality, group_by)


def _dendrogram_source(
    data: AnnData | MuData | Atlas,
    modality: str | None,
    group_by: str,
    *,
    use_key: str | None,
) -> tuple[AnnData, str]:
    """
    Return the data object a dendrogram is read or computed from, and `group_by` as it names it.

    Notes
    -----
    An Atlas stores no dendrogram, so it is computed from its PCA embedding here.
    """
    if _is_atlas(data):
        from cellestial.frames._container import _AtlasContainer

        return _AtlasContainer(data).dendrogram(
            group_by, modality=modality, use_key=use_key
        ), group_by
    return _modality_source(data, modality, group_by)


def _check_ranked_column(group_by: str | None, ranked_by: object, *, ranking_key: str) -> None:
    """Raise when a given `group_by` is not the column a stored ranking was computed for."""
    if group_by is not None and group_by != ranked_by:
        msg = (
            f"`group_by={group_by!r}` does not match the value used when "
            f"the ranking `{ranking_key}` was computed ({ranked_by!r}). "
            "Omit `group_by` to inherit it, or recompute the ranking for the desired column."
        )
        raise InvalidArgumentError(msg)


def _container_column(data: AnnData | MuData | Atlas, modality: str | None, group_by: str) -> str:
    """
    Return the container's name for a group column that came from a modality.

    Notes
    -----
    The inverse of `_modality_source`. A ranking stores the group column under
    the modality's own name, but the plotted frame is built from the container,
    where that column is qualified as `modality:column`.
    """
    return _container(data).container_column(modality, group_by)


_default_format_warning = warnings.formatwarning


def _format_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    line: str | None = None,
) -> str:
    """Render a cellestial warning as one line; delegate other warnings unchanged."""
    if issubclass(category, CellestialWarning):
        return f"{category.__name__}: {message}\n"
    return _default_format_warning(message, category, filename, lineno, line)


# Installed once rather than swapped per call, which was not thread-safe.
warnings.formatwarning = _format_warning  # ty:ignore[invalid-assignment]


def _warn(message: str) -> None:
    """
    Emit a `CellestialWarning` rendered without the source location.

    Parameters
    ----------
    message : str
        The warning message.

    Notes
    -----
    The warning is still attributed to the first caller outside cellestial so
    `warnings` filters and per-location de-duplication behave sensibly, but
    it is displayed as a single clean line.
    """
    caller = inspect.currentframe()
    caller = caller.f_back if caller is not None else None
    stacklevel = 2
    while caller is not None and caller.f_code.co_filename.startswith(_PACKAGE_ROOT):
        stacklevel += 1
        caller = caller.f_back
    warnings.warn(message, CellestialWarning, stacklevel=stacklevel)


def _drop_nonfinite_rows(frame: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """Keep rows whose selected numeric columns are present and finite."""
    numeric_columns = [
        column
        for column in dict.fromkeys(columns)
        if column in frame.columns and frame.schema[column].is_numeric()
    ]
    if not numeric_columns:
        return frame
    return frame.filter(
        pl.all_horizontal(
            pl.col(column).is_not_null() & pl.col(column).is_finite() for column in numeric_columns
        )
    )


def _filter_groups(
    frame: pl.DataFrame,
    *,
    column: str,
    groups: Sequence[str] | str | None = None,
    drop: Sequence[str] | str | None = None,
    column_parameter: str = "group_by",
) -> pl.DataFrame:
    """
    Keep `groups` and remove `drop` from a categorical `column`.

    Parameters
    ----------
    frame : pl.DataFrame
        Frame to filter.
    column : str
        Column holding the category labels.
    groups : Sequence[str] | str | None, default=None
        Categories to keep. `None` keeps every category.
    drop : Sequence[str] | str | None, default=None
        Categories to remove. `None` removes none.
    column_parameter : str, default='group_by'
        Name of the parameter that supplied `column`, used in messages.

    Returns
    -------
    pl.DataFrame
        The filtered frame.

    Raises
    ------
    KeyNotFoundError
        If a requested category is absent from `column`.

    Notes
    -----
    A `column` that is not `Categorical` is returned unfiltered with a warning.
    Call this before any other row filter, so a category whose rows another
    filter would remove is still recognised.
    """
    if groups is None and drop is None:
        return frame

    if not isinstance(frame[column].dtype, (pl.Categorical, pl.Enum)):
        if groups is not None:
            _warn(f"{column_parameter} `{column}` is not categorical, `groups` filter ignored")
        if drop is not None:
            _warn(f"{column_parameter} `{column}` is not categorical, `drop` filter ignored")
        return frame

    available = frame[column].unique().drop_nulls().to_list()
    if groups is not None:
        groups = [groups] if isinstance(groups, str) else list(groups)
        _require_categories(
            groups, available, parameter="groups", column=column, column_parameter=column_parameter
        )
        frame = frame.filter(pl.col(column).is_in(groups))
    if drop is not None:
        drop = [drop] if isinstance(drop, str) else list(drop)
        _require_categories(
            drop, available, parameter="drop", column=column, column_parameter=column_parameter
        )
        frame = frame.filter(~pl.col(column).is_in(drop).fill_null(False))
    return frame


def _require_categories(
    values: Sequence[str],
    available: Sequence[str],
    *,
    parameter: str,
    column: str,
    column_parameter: str,
) -> None:
    """Raise `KeyNotFoundError` naming the `values` missing from `available`."""
    unknown = [value for value in values if value not in available]
    if unknown:
        by_lowercase = {str(option).lower(): str(option) for option in available}
        suggestions = []
        for value in unknown:
            matches = get_close_matches(str(value).lower(), list(by_lowercase), n=1)
            if matches:
                suggestions.append(repr(by_lowercase[matches[0]]))
        hint = f"; did you mean {', '.join(suggestions)}?" if suggestions else "."
        msg = (
            f"`{parameter}` {unknown!r} not found in {column_parameter} `{column}`{hint} "
            f"Available: {sorted(available)!r}."
        )
        raise KeyNotFoundError(msg)


def _build_tooltips(
    *,
    tooltips: list[str] | str,
    cluster_name: str,
    key: str | None = None,
    title: str | None = None,
    clustering: bool = False,
) -> FeatureSpec | Literal["none"]:
    """Builds the tooltips for the plot."""
    if tooltips == "none":
        return "none"

    tooltips_object = layer_tooltips()
    for tooltip in tooltips:
        if clustering:
            if tooltip != key:
                tooltips_object.line(f"{tooltip}|@{tooltip}")
            else:
                tooltips_object.line(f"{cluster_name}|@{key}")
        else:
            tooltips_object.line(f"{tooltip}|@{tooltip}")
    if title is not None:
        tooltips_object.title(title)

    return tooltips_object


_TOOLTIP_LINE_RE = re.compile(r"@(?:\{([^}]+)\}|([\w.\-^]+))")

# Names the plot computes from the data, e.g. `..count..`.
_COMPUTED_NAME_RE = re.compile(r"\.\.\w+\.\.")


def _tooltip_fields(spec: FeatureSpec) -> list[str]:
    """
    Extract data variable names referenced by a `layer_tooltips` FeatureSpec.

    Notes
    -----
    Aesthetic references (`^aes`) are skipped because they are not data columns.
    """
    spec_dict = spec.as_dict()
    fields = list(spec_dict.get("variables") or [])
    for line in spec_dict.get("lines") or []:
        for braced, bare in _TOOLTIP_LINE_RE.findall(line):
            fields.append(braced or bare)
    for fmt in spec_dict.get("formats") or []:
        field = fmt.get("field", "")
        if not field or field.startswith("^"):
            continue
        fields.append(field.removeprefix("@"))
    return fields


def _validate_tooltips(
    tooltips: Sequence[str] | FeatureSpec | Literal["none"] | None,
    frame: pl.DataFrame,
) -> None:
    """
    Raise KeyNotFoundError if any tooltip field is not a column in `frame`.

    Notes
    -----
    Names between double dots, e.g. `..count..`, are computed while the plot is
    drawn, so they are never columns and pass the check.
    """
    if isinstance(tooltips, FeatureSpec):
        fields = _tooltip_fields(tooltips)
    elif isinstance(tooltips, Sequence) and not isinstance(tooltips, str):
        fields = list(tooltips)
    else:
        return
    missing = [
        f for f in fields if f not in frame.columns and not _COMPUTED_NAME_RE.fullmatch(str(f))
    ]
    if missing:
        msg = f"Tooltip fields not in data: {missing}."
        hint = _did_you_mean(missing, frame.columns)
        if hint:
            msg += f" {hint}"
        raise KeyNotFoundError(msg)


def _qualified_alternatives(data: AnnData | MuData | Atlas | None, key: str) -> list[str]:
    """
    Return metadata columns that differ from `key` only by a modality prefix.

    Notes
    -----
    A modality's columns are carried on the container as `modality:column`, so a
    bare name is a natural thing to reach for and a confusing thing to be told
    does not exist.
    """
    if data is None:
        return []
    return [
        name
        for name in _container(data).observation_columns()
        if name != key and name.partition(":")[2] == key
    ]


def _validate_aesthetic_columns(
    frame: pl.DataFrame,
    *,
    data: AnnData | MuData | Atlas | None = None,
    **aesthetics: str | None,
) -> None:
    """Raise KeyNotFoundError if an aesthetic argument does not name a column in `frame`."""
    for aesthetic, column in aesthetics.items():
        if column is None or column in frame.columns:
            continue
        lines = [f"`{aesthetic}={column!r}` is not a column in the data."]
        if aesthetic in {"color", "fill"}:
            lines.append(f"For a constant {aesthetic}, use `geom_{aesthetic}={column!r}`.")
        alternatives = _qualified_alternatives(data, column)
        if alternatives:
            lines.append(
                f"Did you mean one of {alternatives}? "
                "Columns belonging to a modality carry its prefix."
            )
        lines.append(f"Available columns: {frame.columns}")
        raise KeyNotFoundError("\n".join(lines))


def _resolve_tooltips(
    tooltips: Literal["none"] | Sequence[str] | FeatureSpec | None,
    *,
    data: AnnData | MuData | Atlas,
    variable_keys: list[str],
    defaults: Sequence[str],
    metadata_columns: list[str] | None = None,
    axis: Literal[0, 1] = 0,
) -> Sequence[str] | FeatureSpec | Literal["none"]:
    """
    Resolve tooltips. `defaults` apply only when tooltips is None.

    Notes
    -----
    Extends `variable_keys` in place with any tooltip fields that are variable
    names. When `metadata_columns` is provided, the tooltip fields are routed
    onto the requested `axis` (observation metadata for axis 0, variable
    metadata for axis 1) so callers can request a narrow frame from
    `build_frame`.
    """
    if tooltips is None:
        fields = list(defaults)
        resolved: Sequence[str] | FeatureSpec | Literal["none"] = fields
    elif isinstance(tooltips, str):
        if tooltips != "none":
            msg = (
                f"`tooltips={tooltips!r}` is not accepted: the only string is 'none'. "
                f"For one column, pass a list: `tooltips=[{tooltips!r}]`."
            )
            raise InvalidArgumentError(msg)
        fields = []
        resolved = tooltips
    elif isinstance(tooltips, FeatureSpec):
        fields = _tooltip_fields(tooltips)
        resolved = tooltips
    elif isinstance(tooltips, Sequence):
        fields = list(tooltips)
        resolved = fields
    else:
        msg = (
            "`tooltips` must be 'none', a sequence of column names or a `layer_tooltips()` "
            f"spec, but received {type(tooltips)}."
        )
        raise InvalidArgumentTypeError(msg)

    if metadata_columns is None:
        # No narrowing requested; only pull gene tooltip fields into variable_keys.
        for variable in _select_variable_keys(data, fields):
            if variable not in variable_keys:
                variable_keys.append(variable)
    else:
        _collect_aes_columns(
            data,
            keys=fields,
            mapping=None,
            metadata_columns=metadata_columns,
            variable_keys=variable_keys,
            axis=axis,
        )
    return resolved


def _range_inclusive(start: float, stop: float, step: int) -> list[float]:
    """Return a list of rounded numbers between start and stop, inclusive."""
    if step < 1:
        msg = f"`step` must be >= 1, but received {step}."
        raise InvalidArgumentError(msg)
    span = abs(stop - start)
    if span == 0:
        return [start]
    if step == 1:
        return [stop]

    # Interpolate from the endpoints so both of them are always hit, and round
    # to enough decimals to keep neighbouring values distinct.
    decimals = max(0, -floor(log10(span / (step - 1))) + 1)
    values = {
        round(start + (stop - start) * index / (step - 1), decimals) for index in range(step)
    }
    return sorted(values)


def _resolve_midpoint(
    series: pl.Series,
    midpoint: Literal["mean", "median", "mid"] | float,
) -> float:
    """Resolve and validate the midpoint of a diverging color scale."""
    finite_series = series.filter(series.is_not_null() & series.is_finite())
    if finite_series.is_empty():
        msg = "Cannot resolve `midpoint` without finite data values."
        raise InvalidArgumentError(msg)
    data_min = cast("float", finite_series.min())
    data_max = cast("float", finite_series.max())

    if isinstance(midpoint, bool):
        msg = "`midpoint` must be a number or one of 'mean', 'median', or 'mid'."
        raise InvalidArgumentTypeError(msg)
    if isinstance(midpoint, Real):
        mid_value = float(midpoint)
    elif midpoint == "mean":
        mid_value = cast("float", finite_series.mean())
    elif midpoint == "median":
        mid_value = cast("float", finite_series.median())
    elif midpoint == "mid":
        mid_value = (data_min + data_max) / 2
    elif isinstance(midpoint, str):
        msg = "`midpoint` must be one of 'mean', 'median', or 'mid', or a number."
        raise InvalidArgumentError(msg)
    else:
        msg = "`midpoint` must be a number or one of 'mean', 'median', or 'mid'."
        raise InvalidArgumentTypeError(msg)

    if not isfinite(mid_value):
        msg = "`midpoint` must be finite."
        raise InvalidArgumentError(msg)

    if not data_min <= mid_value <= data_max:
        msg = (
            f"`midpoint` ({mid_value}) must be within the finite data range "
            f"[{data_min}, {data_max}]."
        )
        raise InvalidArgumentError(msg)

    return mid_value


def _automatic_point_size(count: int) -> float:
    """
    Return a point size that keeps an embedding of `count` cells readable.

    Notes
    -----
    Up to 17,000 cells the points are treated as balls that share one total
    volume, so the size follows the cube root of the number of cells. Beyond that
    such points would merge into solid shapes, so the size falls faster and
    reaches 0.1 at a million cells. The limits keep a few cells from hiding each
    other and many millions from fading away.
    """
    reference_count, reference_size = 17_000, 1.3
    exponent = 1 / 3
    if count > reference_count:
        exponent = math.log(reference_size / 0.1) / math.log(1_000_000 / reference_count)
    size = reference_size * (reference_count / max(count, 1)) ** exponent
    return min(max(size, 0.1), 4.0)


# The blues of ggrust's dusk palette, light to dark.
_DUSK_BLUES = ["#b3d4ff", "#70adfb", "#2885ef", "#0161bd", "#004387", "#012854"]


# The default colors of categories: the orange and blue of dusk, brightened so that
# tiny points stay vivid. The first eight also stay apart for color-blind readers,
# so keep the order.
_BRIGHT_DUSK = [
    "#f5781e",
    "#2f86e8",
    "#c61c71",
    "#42ec97",
    "#ff97ff",
    "#ffbd00",
    "#00b3a1",
    "#a168b3",
    "#ec4c68",
    "#5e55e3",
    "#71d0c6",
    "#ff7b8e",
    "#a139bd",
    "#b34c42",
    "#ff68c6",
    "#4ca1bd",
    "#55c6ff",
    "#d08e5e",
    "#1c7b97",
    "#d04297",
    "#f6bd71",
    "#4c9771",
    "#ffa109",
    "#bd71ff",
    "#aac655",
    "#7b84d9",
    "#84aaec",
    "#f6a1aa",
    "#718e00",
    "#bd8409",
]


def _blend_colors(colors: Sequence[str], target: str, weight: float) -> list[str]:
    """Return the hex colors moved towards the hex color `target`."""
    target_channels = bytes.fromhex(target[1:])
    return [
        "#"
        + "".join(
            f"{round(channel * (1 - weight) + target_channel * weight):02x}"
            for channel, target_channel in zip(
                bytes.fromhex(color[1:]), target_channels, strict=True
            )
        )
        for color in colors
    ]


# Bright dusk, then the same colors darker, then lighter. Adding categories never
# changes the colors of the earlier ones.
_CATEGORY_COLORS = [
    *_BRIGHT_DUSK,
    *_blend_colors(_BRIGHT_DUSK, "#000000", 0.4),
    *_blend_colors(_BRIGHT_DUSK, "#ffffff", 0.5),
]


def category_colors(n: int) -> list[str]:
    """
    Return the default colors of `n` groups, in the order of the groups.

    Parameters
    ----------
    n : int
        Number of groups, counting the ones that are not plotted.

    Returns
    -------
    list[str]
        Hex colors, one per group. After 90 groups the colors start over.

    Raises
    ------
    InvalidArgumentTypeError
        If `n` is not an integer.
    InvalidArgumentError
        If `n` is negative.

    Notes
    -----
    The color of a group depends only on its position among all groups of the column.
    Groups that are filtered out keep their position, so the others keep their colors:
    look a color up by the position among all groups, not among the plotted ones.

    `violin`, `boxplot`, `histogram`, `ridge` and `highest_expressed_genes` have other
    default colors, and so do the annotation tracks of `annotated_heatmap` that do not
    show its groups.

    Examples
    --------
    .. jupyter-execute::

        import cellestial as cl

        groups = ["B cell", "Monocyte", "T cell"]
        dict(zip(groups, cl.category_colors(len(groups))))
    """
    if isinstance(n, bool) or not isinstance(n, Integral):
        msg = (
            f"`n` must be an integer, the number of groups, but received {n!r} "
            f"({type(n).__name__}). For a list of groups, pass its length: `len(groups)`."
        )
        raise InvalidArgumentTypeError(msg)
    if n < 0:
        msg = f"`n` must be 0 or more, the number of groups, but received {n}."
        raise InvalidArgumentError(msg)
    return [_CATEGORY_COLORS[position % len(_CATEGORY_COLORS)] for position in range(n)]


def _categorical_scale(
    series: pl.Series, aesthetic: Literal["color", "fill"], **scale_kwargs: Any
) -> FeatureSpec:
    """
    Return the default scale of a categorical column.

    Notes
    -----
    The color of a category depends only on its position among all categories of the
    column, neither on how many there are nor on which ones are plotted. Above 90
    categories the colors start over, and a warning names the column when two plotted
    categories share one. `scale_kwargs` go to the scale, e.g. its `name`.
    """
    present = series.drop_nulls().unique()
    positions = (
        # the dtype keeps the categories that were filtered out
        present.to_physical().sort().to_list()
        if isinstance(series.dtype, pl.Enum)
        else range(len(present))
    )
    colors = category_colors(max(positions, default=-1) + 1)
    values = [colors[position] for position in positions]
    if len(set(values)) < len(values):
        message = (
            f"`{series.name}` has more categories ({len(values)} plotted) than the default "
            f"palette has colors ({len(_CATEGORY_COLORS)}), so some share a color. Plot fewer "
            f"categories, or add a scale of your own, e.g. `scale_{aesthetic}_hue()`."
        )
        warnings.warn(message, CellestialWarning, stacklevel=3)
    if aesthetic == "color":
        return scale_color_manual(values=values, **scale_kwargs)
    return scale_fill_manual(values=values, **scale_kwargs)


def _mapped_categorical_scales(frame: Any, mapping: FeatureSpec) -> list[FeatureSpec]:
    """Return the default scale of every `color` and `fill` mapped to categories."""
    scales: list[FeatureSpec] = []
    if not isinstance(frame, pl.DataFrame):
        return scales
    mapped = mapping.as_dict()
    for aesthetic in ("color", "fill"):
        column = mapped.get(aesthetic)
        if not isinstance(column, str) or column not in frame.columns:
            continue
        if frame[column].dtype in (pl.Categorical, pl.Enum, pl.String, pl.Boolean):
            scales.append(_categorical_scale(frame[column], aesthetic))
    return scales


def _color_gradient(
    series,
    color_low=None,
    color_mid=None,
    color_high=None,
    midpoint: Literal["mean", "median", "mid"] | float = "median",
) -> FeatureSpec:
    """
    Create a gradient color feature.

    Parameters
    ----------
    series : polars.Series
        Series to find the mid point of.
    color_low : str
        The color to use for the low end of the color gradient.
    color_mid : str
       The color to use for the mid part of the color gradient.
    color_high : str | None
        The color to use for the high end of the color gradient. `None` continues
        from `color_low` through the dusk blues, or ends at the darkest when
        `color_mid` is given.
    midpoint : {'mean', 'median', 'mid'} | float, default='median'
        The midpoint (in data value) of the color gradient.
        Can be 'mean', 'median' and 'mid' or a number (float or int).
        If 'mean', the midpoint is the mean of the data.
        If 'median', the midpoint is the median of the data.
        If 'mid', the midpoint is the mean of 'min' and 'max' of the data.
        Non-finite data values are ignored. Numeric midpoints must be finite and
        within the finite data range.

    Returns
    -------
    FeatureSpec
        FeatureSpec object with the gradient color feature.
    """
    if color_high is None:
        if color_mid is None:
            return scale_color_gradientn(colors=[color_low or "#ececec", *_DUSK_BLUES])
        color_high = _DUSK_BLUES[-1]
    if color_mid is None:
        return scale_color_continuous(low=color_low, high=color_high)
    else:
        mid_value = _resolve_midpoint(series, midpoint)

        return scale_color_gradient2(
            low=color_low,
            mid=color_mid,
            high=color_high,
            midpoint=mid_value,
        )


def _fill_gradient(
    series,
    color_low=None,
    color_mid=None,
    color_high=None,
    midpoint: Literal["mean", "median", "mid"] | float = "median",
) -> FeatureSpec:
    """
    Create a gradient color feature.

    Parameters
    ----------
    series : polars.Series
        Series to find the mid point of.
    color_low : str
        The color to use for the low end of the color gradient.
    color_mid : str
       The color to use for the mid part of the color gradient.
    color_high : str | None
        The color to use for the high end of the color gradient. `None` continues
        from `color_low` through the dusk blues, or ends at the darkest when
        `color_mid` is given.
    midpoint : {'mean', 'median', 'mid'} | float, default='median'
        The midpoint (in data value) of the color gradient.
        Can be 'mean', 'median' and 'mid' or a number (float or int).
        If 'mean', the midpoint is the mean of the data.
        If 'median', the midpoint is the median of the data.
        If 'mid', the midpoint is the mean of 'min' and 'max' of the data.
        Non-finite data values are ignored. Numeric midpoints must be finite and
        within the finite data range.

    Returns
    -------
    FeatureSpec
        FeatureSpec object with the gradient color feature.
    """
    if color_high is None:
        if color_mid is None:
            return scale_fill_gradientn(colors=[color_low or "#ececec", *_DUSK_BLUES])
        color_high = _DUSK_BLUES[-1]
    if color_mid is None:
        return scale_fill_continuous(low=color_low, high=color_high)
    else:
        mid_value = _resolve_midpoint(series, midpoint)

        return scale_fill_gradient2(
            low=color_low,
            mid=color_mid,
            high=color_high,
            midpoint=mid_value,
        )


'''
def _key_style(data: AnnData, key: str) -> str:
    """Find the layers with the given key."""
    if key in data.obs.columns:
        origin = "obs"
    elif key in data.var_names:
        origin = "obs"
    elif key in data.var.columns:
        origin = "var"
'''


def _wrap_legend(frame: pl.DataFrame, fill: str | None, color: str | None) -> FeatureSpec:
    legend = guides()
    # CASE1: LEGEND IS SEPARATED BY FILL
    if fill is not None:
        n_distinct = frame.select(fill).unique().height
        if n_distinct > 10:
            ncol = ceil(n_distinct / 10)
            legend = guides(fill=guide_legend(ncol=ncol))
    # CASE2: LEGEND IS SEPARATED BY COLOR
    if color is not None:
        n_distinct = frame.select(color).unique().height
        if n_distinct > 10:
            ncol = ceil(n_distinct / 10)
            legend = guides(color=guide_legend(ncol=ncol))

    return legend


def _reject_sequence_key(key: object, *, singular: str, plural: str) -> None:
    """Reject a collection (sequence, set, array) where one key is expected, naming the plural."""
    if key is None or isinstance(key, (str, bytes)):
        return
    if isinstance(key, Iterable):
        count = "several keys"
        if isinstance(key, Sized):
            count = f"{len(key)} key" if len(key) == 1 else f"{len(key)} keys"
        msg = (
            f"`{singular}` plots a single key but received {count}. "
            f"Use `{plural}` for multiple keys."
        )
        raise InvalidArgumentTypeError(msg)


def _require_feature_key(data: AnnData | MuData | Atlas, key: str | None) -> None:
    """Validate that a provided color key resolves to a known column or variable."""
    if key is None:
        return
    container = _container(data)
    if key in container.observation_columns() or container.owns_variable(key):
        return
    msg = f"Key `{key}` not found.\nLooked in observation metadata and variable (gene) names."
    hint = _did_you_mean(key, [*container.observation_columns(), *container.variable_names()])
    if hint:
        msg += f"\n{hint}"
    raise KeyNotFoundError(msg)


def _require_add_keys(
    data: AnnData | MuData | Atlas,
    add_keys: Sequence[str] | None,
    frame_columns: Sequence[str] = (),
) -> None:
    """
    Validate that every `add_keys` name resolves to a column or variable.

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        The single-cell data object.
    add_keys : Sequence[str] | None
        The extra names to materialise into the frame.
    frame_columns : Sequence[str], default=()
        Columns of the plot's frame, e.g. embeddings; names found there are accepted.

    Raises
    ------
    KeyNotFoundError
        If a name is neither a metadata column, a variable name, nor a frame column.
    """
    if not add_keys:
        return
    container = _container(data)
    observation_columns = container.observation_columns()
    missing = [
        key
        for key in add_keys
        if key not in observation_columns
        and key not in frame_columns
        and not container.owns_variable(key)
    ]
    if not missing:
        return
    msg = (
        f"`add_keys` names not found: {missing}.\n"
        "Looked in observation metadata and variable (gene) names."
    )
    hint = _did_you_mean(missing, [*observation_columns, *container.variable_names()])
    if hint:
        msg += f"\n{hint}"
    raise KeyNotFoundError(msg)


def _is_variable_key(data: AnnData | MuData | Atlas, key: str | None) -> bool:
    if key is None:
        return False

    return _container(data).owns_variable(key)


def _are_variables(data: AnnData | MuData | Atlas, keys: Sequence[str] | None) -> bool:
    if keys is None:
        return False

    container = _container(data)
    return all(container.owns_variable(key) for key in keys)


def _is_observation_key(data: AnnData | MuData | Atlas, key: str | None) -> bool:
    if key is None:
        return False

    return key in _container(data).observation_columns()


def _are_observations(data: AnnData | MuData | Atlas, keys: Sequence[str] | None) -> bool:
    if keys is None:
        return False

    columns = _container(data).observation_columns()
    return all(key in columns for key in keys)


def _select_variable_keys(
    data: AnnData | MuData | Atlas,
    keys: Sequence[str] | None,
) -> list[str]:
    """
    From given keys, select only those that are variable keys, each once.

    Notes
    -----
    Keys often come from several aesthetics, and one gene mapped to two of
    them (`x` and `color`) is still one frame column.
    """
    if keys is None:
        return []

    container = _container(data)
    return [key for key in dict.fromkeys(keys) if container.owns_variable(key)]


def _collect_aes_columns(
    data: AnnData | MuData | Atlas,
    *,
    keys: Sequence[str | None],
    mapping: FeatureSpec | None,
    metadata_columns: list[str],
    variable_keys: list[str],
    axis: Literal[0, 1] = 0,
) -> None:
    """
    Route `keys` and `mapping` references into metadata vs variable buckets.

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        The single-cell data object.
    keys : Sequence[str | None]
        Explicit string references (e.g., the color key, x/y keys).
        `None` entries are skipped.
    mapping : FeatureSpec | None
        A `ggrust.aes(...)` result. Any string value in its dict is
        treated as a column reference; non-string values are skipped.
    metadata_columns : list[str]
        Mutated in place: references that match observation metadata columns
        (axis=0) or variable metadata columns (axis=1) are appended.
    variable_keys : list[str]
        Mutated in place: references that match variable names (gene names)
        are appended. Only relevant for axis=0; ignored for axis=1.
    axis : {0, 1}, default=0
        The axis the frame is being built for.

    Notes
    -----
    Mutates both `metadata_columns` and `variable_keys` in place so callers
    can pass them directly to `build_frame` for a minimal materialised frame.
    """
    container = _container(data)
    metadata_pool = (
        set(container.observation_columns()) if axis == 0 else set(container.variable_columns())
    )
    candidates: list[str] = []
    for key in keys:
        if isinstance(key, str):
            candidates.append(key)
    if mapping is not None:
        for value in mapping.as_dict().values():
            if isinstance(value, str):
                candidates.append(value)

    # Metadata is tested first, so a modality-qualified metadata column such as
    # `rna:leiden` resolves as a column and never reaches variable resolution.
    for candidate in candidates:
        if candidate in metadata_pool:
            if candidate not in metadata_columns:
                metadata_columns.append(candidate)
        elif axis == 0 and container.owns_variable(candidate) and candidate not in variable_keys:
            variable_keys.append(candidate)


def _is_observation_feature(data: AnnData | MuData | Atlas, key: str | None) -> bool:
    """Check whether the key is in observations axis (axis=0)."""
    if key is None:
        return False

    container = _container(data)
    return key in container.observation_columns() or container.owns_variable(key)


def _are_observation_features(data: AnnData | MuData | Atlas, keys: Sequence[str] | None) -> bool:
    """Check whether all the keys are in observations axis (axis=0)."""
    if keys is None:
        return False

    container = _container(data)
    columns = container.observation_columns()
    return all((key in columns or container.owns_variable(key)) for key in keys)


def _is_variable_feature(data: AnnData | MuData | Atlas, key: str | None) -> bool:
    """Check whether the key is in variable axis (axis=1)."""
    if key is None:
        return False

    return key in _container(data).variable_columns()


def _are_variable_features(data: AnnData | MuData | Atlas, keys: Sequence[str] | None) -> bool:
    """Check whether all the keys are in variable axis (axis=1)."""
    if keys is None:
        return False

    columns = _container(data).variable_columns()
    return all(key in columns for key in keys)


def _reject_renamed_embedding_kwargs(geom_kwargs: dict[str, object]) -> None:
    """
    Reject the removed `use_key` and `basis` before they reach the geom.

    Parameters
    ----------
    geom_kwargs : dict[str, object]
        Extra keyword arguments a dimensional plot forwards to its geom.

    Raises
    ------
    UnknownParameterError
        If `geom_kwargs` holds `use_key` or `basis`.
    """
    if "use_key" in geom_kwargs:
        msg = (
            "`use_key` was renamed to `embedding_key`; "
            f"pass `embedding_key={geom_kwargs['use_key']!r}`."
        )
        raise UnknownParameterError(msg)
    if "basis" in geom_kwargs:
        msg = f"to choose a stored embedding pass `embedding_key={geom_kwargs['basis']!r}`."
        raise UnknownParameterError(msg)


def _reject_removed_variable_keys(geom_kwargs: dict[str, object], function: str) -> None:
    """
    Reject the removed `variable_keys` before it reaches the geom.

    Parameters
    ----------
    geom_kwargs : dict[str, object]
        Extra keyword arguments a plot forwards to its geom.
    function : str
        The public function name shown in the message.

    Raises
    ------
    UnknownParameterError
        If `geom_kwargs` holds `variable_keys`.
    """
    if "variable_keys" in geom_kwargs:
        msg = f"`variable_keys` was removed from `{function}`; pass the same names as `add_keys=`."
        raise UnknownParameterError(msg)


def _resolve_embedding_key(
    data: AnnData | MuData | Atlas,
    dimensions: str,
    embedding_key: str | None,
    xy: Sequence[int],
) -> str:
    """
    Resolve the column-name prefix used to index an embedding in the built frame.

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        Single-cell data object providing the embedding store.
    dimensions : str
        Embedding family, e.g. `"umap"`, `"pca"`, `"tsne"`.
    embedding_key : str | None
        Explicit embedding key. When provided, no search is performed.
    xy : Sequence[int]
        Axis indices requested (1-based); used to filter shape-eligible
        candidates during fallback.

    Returns
    -------
    str
        Uppercase column-name prefix.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.
    KeyNotFoundError
        If no embedding matches the requested family.

    Notes
    -----
    `build_frame` emits embedding columns as `f"{KEY.upper()}{n}"`, so callers
    compose axis names like `X_UMAP1` / `X_UMAP2` by appending the axis
    index to the prefix returned here.

    Resolution rules:

    1. If `embedding_key` is given, return it uppercased.
    2. Otherwise, against `f"X_{dimensions.upper()}"`:
       - exact (case-insensitive) match -> return it silently.
       - no exact, but prefix matches exist -> pick the candidate whose
         dimensionality is sufficient for `max(xy)` (shortest name on ties),
         warn the user, and suggest `embedding_key` to silence.
       - no candidate -> raise `KeyNotFoundError`.
    """
    if embedding_key is not None:
        return embedding_key.upper()

    shapes = _container(data).observation_embedding_widths()
    candidates = list(shapes)

    target = f"X_{dimensions.upper()}"
    needed = max(xy)
    search_targets = (target, dimensions.upper())  # accept bare `UMAP` too, not only `X_UMAP`

    for key in candidates:
        if key.upper() in search_targets:
            return key.upper()

    prefix_matches = [
        key for key in candidates if any(key.upper().startswith(t) for t in search_targets)
    ]
    if not prefix_matches:
        msg = (
            f"No embedding found for `dimensions='{dimensions}'`\n"
            f"(looked for `{target}` or any key starting with it).\n"
            f"Available embeddings: {candidates}."
        )
        raise KeyNotFoundError(msg)

    eligible = [key for key in prefix_matches if shapes[key] >= needed]
    pool = eligible or prefix_matches
    chosen = sorted(pool, key=lambda key: (len(key), key))[0]

    alternatives = sorted(prefix_matches)
    _warn(
        f"No embedding named `{target}` found; "
        f"using `{chosen}` with (shape={shapes[chosen]})\n"
        f"Alternatives: {alternatives}, Rest: {sorted(set(candidates) - set(alternatives))}.\n"
        "Pass `embedding_key='...'` to use a specific key."
    )
    return chosen.upper()


def _determine_axis(
    data: AnnData | MuData | Atlas,
    keys: str | Sequence[str],
    companions: Sequence[str | None] = (),
) -> Literal[0, 1]:
    """
    Determine the axis based on the given key or keys.

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        The single-cell data object.
    keys : str | Sequence[str]
        The keys the axis is being determined for.
    companions : Sequence[str | None], default=()
        Other column references from the same call, such as the grouping and
        aesthetic keys. Used only to break a tie. `None` entries are ignored.

    Raises
    ------
    EmptySelectionError
        If `keys` is empty.
    KeyNotFoundError
        If a key names no observation or variable column, nor a variable.
    InvalidArgumentError
        If the keys mix observation-only and variable-only columns.

    Notes
    -----
    A name can sit on both axes: quality-control metrics like `total_counts`
    are commonly stored per observation *and* per variable, so a key naming one
    is genuinely ambiguous. When the same call also references a column that
    belongs to only one axis, that settles it. With nothing to break the tie the
    variables axis wins, as it always has.
    """
    if isinstance(keys, str):
        keys = [keys]
    _container(data)  # reject unsupported data objects up front
    if len(keys) == 0:
        msg = "Cannot determine the axis without keys; `keys` is empty. Pass at least one key."
        raise EmptySelectionError(msg)
    on_variables = _are_variable_features(data, keys)
    on_observations = _are_observation_features(data, keys)

    if on_variables and on_observations:
        hints = [companion for companion in companions if companion is not None]
        if hints:
            hints_on_variables = _are_variable_features(data, hints)
            hints_on_observations = _are_observation_features(data, hints)
            if hints_on_observations and not hints_on_variables:
                return 0
            if hints_on_variables and not hints_on_observations:
                return 1
        return 1

    if on_variables:
        return 1
    if on_observations:
        return 0

    unknown = [
        key
        for key in keys
        if not (_is_observation_feature(data, key) or _is_variable_feature(data, key))
    ]
    if not unknown:
        msg = (
            f"Could not determine the axis with given keys ({keys}): they mix observation "
            "and variable columns. Pass keys from one axis only."
        )
        raise InvalidArgumentError(msg)
    container = _container(data)
    msg = (
        f"Keys {unknown} not found; looked in observation metadata, variable metadata "
        "and variable names."
    )
    hint = _did_you_mean(
        unknown,
        [
            *container.observation_columns(),
            *container.variable_columns(),
            *container.variable_names(),
        ],
    )
    if hint:
        msg += f" {hint}"
    raise KeyNotFoundError(msg)
