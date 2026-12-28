from __future__ import annotations

__lazy_modules__ = ["anndata", "ggrust", "ggrust.plot.core", "mudata"]

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import polars as pl
from anndata import AnnData
from ggrust import (
    aes,
    geom_boxplot,
    geom_histogram,
    geom_jitter,
    geom_point,
    geom_sina,
    geom_violin,
    ggplot,
    ggtb,
    position_dodge,
    position_jitterdodge,
)
from ggrust.plot.core import FeatureSpec, PlotSpec
from mudata import MuData

from cellestial.frames import build_frame
from cellestial.layers.utilities import _reject_mapping_clash
from cellestial.themes import _THEME_DIST
from cellestial.util import (
    _collect_aes_columns,
    _determine_axis,
    _drop_nonfinite_rows,
    _filter_groups,
    _resolve_tooltips,
    _validate_aesthetic_columns,
    _validate_tooltips,
    _warn,
)
from cellestial.util.errors import InvalidArgumentError, _unsupported_data_type
from cellestial.util.utilities import _is_atlas

if TYPE_CHECKING:
    from cytoplex import Atlas
    from ggrust.plot.core import PlotSpec


def _distribution(
    data: AnnData | MuData | Atlas,
    key: str | Sequence[str],
    *,
    frame: pl.DataFrame | None = None,
    group_by: str | None = None,
    groups: Sequence[str] | str | None = None,
    drop: Sequence[str] | str | None = None,
    mapping: FeatureSpec | None = None,
    geom: Literal["violin", "boxplot", "histogram"] = "violin",
    axis: Literal[0, 1] | None = None,
    color: str | None = None,
    fill: str | None = None,
    threshold: float | None = None,
    add_keys: Sequence[str] | str | None = None,
    tooltips: Literal["none"] | Sequence[str] | FeatureSpec | None = None,
    geom_fill: str | None = None,
    geom_color: str | None = None,
    point_color: str = "#1f1f1f",
    point_alpha: float = 0.7,
    point_size: float = 0.5,
    point_geom: Literal["jitter", "point", "sina"] = "jitter",
    point_mapping: FeatureSpec | None = None,
    observation_id_column: str = "Barcode",
    variable_id_column: str = "Variable",
    points: bool = True,
    interactive: bool = False,
    value_column: str = "value",
    variable_column: str = "variable",
    point_kwargs: dict[str, Any] | None = None,
    **geom_kwargs,
) -> PlotSpec:
    # Handling Data types
    if not isinstance(data, (AnnData, MuData)) and not _is_atlas(data):
        raise _unsupported_data_type(data, AnnData, MuData, "Atlas")

    # HANDLE: mapping
    value_axis = {"x": "the values of `key`"}
    if geom != "histogram":
        value_axis = {"x": "`group_by`", "y": "the values of `key`"}
    _reject_mapping_clash(mapping, function=geom, set_by=value_axis)
    if points:
        _reject_mapping_clash(
            point_mapping,
            function=geom,
            set_by={"x": "`group_by`", "y": "the values of `key`"},
        )
        if point_geom not in ("jitter", "point", "sina"):
            msg = (
                "`point_geom` must be one of ['jitter', 'point', 'sina'], "
                f"but received {point_geom!r}."
            )
            raise InvalidArgumentError(msg)
    mapping = mapping or aes()
    point_mapping = point_mapping or aes()

    # merge standalone color/fill into mapping
    _mapping = mapping.as_dict()
    if color is not None and "color" not in _mapping:
        _mapping["color"] = color
    if fill is not None and "fill" not in _mapping:
        _mapping["fill"] = fill
    mapping = aes(**_mapping)

    mapping_color = _mapping.get("color")
    mapping_fill = _mapping.get("fill")

    # convert to list if single string
    if isinstance(key, str):
        keys = [key]
    elif isinstance(key, Sequence):
        keys = list(key)

    # handle value_column if single key is provided
    if len(keys) == 1:
        value_column = keys[0]

    # the values are unpivoted out of `keys`, so a key cannot also group the rows
    for parameter, column in (
        ("group_by", group_by),
        ("color", mapping_color),
        ("fill", mapping_fill),
    ):
        if column in keys:
            msg = (
                f"`key` {column!r} is also the `{parameter}` column; a key holds the "
                f"values to plot and cannot group them as well.\nPass a numeric key "
                f"(an observation column or a gene) and a categorical `{parameter}`."
            )
            raise InvalidArgumentError(msg)

    # determine separator (group_by)
    group_by = group_by or mapping_fill or mapping_color
    # initialize point kwargs if necessary
    point_kwargs = {} if point_kwargs is None else dict(point_kwargs)

    # determine index to unpivot
    index = list(
        dict.fromkeys(c for c in (group_by, mapping_fill, mapping_color) if c is not None)
    )
    if add_keys is not None:
        if isinstance(add_keys, str):
            add_keys = [add_keys]
        index.extend(add_keys)

    # DETERMINE: axis if not provided
    axis = (
        _determine_axis(data=data, keys=keys, companions=[group_by, mapping_fill, mapping_color])
        if axis is None
        else axis
    )

    # BUILD: the DataFrame (variable_keys is still needed for tooltip resolution)
    variable_keys: list[str] = []
    metadata_columns: list[str] = []
    _collect_aes_columns(
        data,
        keys=[*keys, group_by, mapping_fill, mapping_color, *(add_keys or [])],
        mapping=mapping,
        metadata_columns=metadata_columns,
        variable_keys=variable_keys,
        axis=axis,
    )
    _collect_aes_columns(
        data,
        keys=[],
        mapping=point_mapping,
        metadata_columns=metadata_columns,
        variable_keys=variable_keys,
        axis=axis,
    )
    # Resolve tooltips before the unpivot so tooltip fields reach both the frame
    # and the unpivot index; otherwise the unpivot drops tooltip-only columns.
    # for a single key the `variable` column just repeats the key name, so drop it
    default_tooltips = tooltips is None
    tooltip_defaults = [value_column] if len(keys) == 1 else [variable_column, value_column]
    tooltips = _resolve_tooltips(
        tooltips,
        data=data,
        variable_keys=variable_keys,
        defaults=tooltip_defaults,
        metadata_columns=metadata_columns,
        axis=axis,
    )
    # Keep tooltip-referenced metadata columns through the unpivot.
    for column in metadata_columns:
        if column not in index and column not in keys:
            index.append(column)
    for column in point_mapping.as_dict().values():
        if (
            isinstance(column, str)
            and column not in index
            and column not in keys
            and column not in {value_column, variable_column}
        ):
            index.append(column)
    if frame is None:
        observation_column_name = None if tooltips == "none" else observation_id_column
        variable_column_name = None if tooltips == "none" else variable_id_column
        frame = build_frame(
            data=data,
            variable_keys=variable_keys,
            axis=axis,
            observation_id_column=observation_column_name,
            variable_id_column=variable_column_name,
            metadata_columns=metadata_columns,
        )

    # `color` / `fill` name columns; a literal color here is a common mix-up
    _validate_aesthetic_columns(
        frame, data=data, color=mapping_color, fill=mapping_fill, group_by=group_by
    )

    # booleans plot as 0 / 1, as they did before this check existed
    non_numeric = [
        key
        for key in keys
        if not (frame[key].dtype.is_numeric() or frame[key].dtype == pl.Boolean)
    ]
    if non_numeric:
        msg = (
            f"`key` {non_numeric[0]!r} is not numeric ({frame[non_numeric[0]].dtype}); "
            f"a {geom} plots numeric values.\nPass a numeric observation column or a "
            "gene as `key`, and a categorical column as `group_by`."
        )
        raise InvalidArgumentError(msg)

    if group_by is not None:
        frame = frame.filter(pl.col(group_by).is_not_null())

    # HANDLE: groups / drop filters (categorical-only) on the grouping column
    if group_by is not None:
        frame = _filter_groups(frame, column=group_by, groups=groups, drop=drop)
    else:
        for parameter, value in (("groups", groups), ("drop", drop)):
            if value is not None:
                _warn(
                    f"`{parameter}` filters the `group_by` column, but no `group_by` "
                    f"was given; `{parameter}` filter ignored. Pass `group_by=` to use it."
                )

    # unpivot into a temporary name: for a single key `value_column` equals the key,
    # which polars >= 1.44 rejects as a duplicate column
    frame = frame.unpivot(
        on=keys, index=index, value_name="__value__", variable_name=variable_column
    ).rename({"__value__": value_column})
    frame = _drop_nonfinite_rows(frame, [value_column])
    if threshold is not None:
        frame = frame.filter(pl.col(value_column) >= threshold)
    if group_by is None:
        group_by = variable_column
    elif len(keys) > 1 and group_by != variable_column:
        _warn(
            f"Multiple keys provided; `group_by={group_by!r}` cannot share the "
            f"x-axis with the variable column.\nFalling back to "
            f"`group_by={variable_column!r}`. For a per-key panel, use the plural variant ({geom}s)."
        )
        group_by = variable_column

    # VALIDATE: tooltips were resolved before the frame build / unpivot above.
    _validate_tooltips(tooltips, frame)

    # for a single key the `variable` column just repeats the key name, so drop it
    geom_tooltips = [
        column for column in frame.columns if not (len(keys) == 1 and column == variable_column)
    ]

    # BUILD: the plot
    dst = ggplot(data=frame) + _THEME_DIST

    # add the geom layer
    if geom == "violin":
        dst += geom_violin(
            mapping=aes(
                x=group_by,
                y=value_column,
                **mapping.as_dict(),
            ),
            fill=geom_fill,
            color=geom_color,
            tooltips=geom_tooltips,
            **geom_kwargs,
        )
    elif geom == "boxplot":
        dst += geom_boxplot(
            mapping=aes(
                x=group_by,
                y=value_column,
                **mapping.as_dict(),
            ),
            fill=geom_fill,
            color=geom_color,
            tooltips=geom_tooltips,
            **geom_kwargs,
        )
    elif geom == "histogram":
        # histogram puts the value on the x-axis; grouping rides `fill` (from
        # mapping), not the x-axis, so `group_by` only filters rows here.
        # There are no points to carry the tooltips, so the bars do.
        dst += geom_histogram(
            mapping=aes(
                x=value_column,
                **mapping.as_dict(),
            ),
            fill=geom_fill,
            color=geom_color,
            tooltips=[*geom_tooltips, "..count.."] if default_tooltips else tooltips,
            **geom_kwargs,
        )

    # handle the points (jitter,point,sina)
    if points:
        geom_functions = {
            "jitter": geom_jitter,
            "point": geom_point,
            "sina": geom_sina,
        }
        dodge_width = geom_kwargs.get("width", 0.95)
        positions = {
            "jitter": position_jitterdodge(dodge_width=dodge_width),
            "point": position_dodge(width=dodge_width),
            "sina": None,
        }
        geom_function = geom_functions.get(point_geom, geom_jitter)
        if "position" not in point_kwargs:
            position = positions.get(point_geom, position_jitterdodge())
        else:
            position = point_kwargs.pop("position")

        point_kwargs.update(color=point_color, alpha=point_alpha, size=point_size)
        for key in point_mapping.as_dict():
            point_kwargs.pop(key, None)
        dst += geom_function(
            data=frame,
            mapping=aes(x=group_by, y=value_column, **point_mapping.as_dict()),
            tooltips=tooltips,
            position=position,
            **point_kwargs,
        )

    # handle interactive
    if interactive:
        dst += ggtb(size_zoomin=-1)

    return dst
