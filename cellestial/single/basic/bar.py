from __future__ import annotations

__lazy_modules__ = ["ggrust"]

from typing import TYPE_CHECKING, Literal

import polars as pl
from ggrust import geom_bar, ggtb

from cellestial.layers.utilities import (
    _MAPPING_COLOR_HINT,
    _reject_constant_color_fill,
    _reject_constant_over_mapping,
)
from cellestial.single.base import plot as baseplot
from cellestial.util import _determine_axis, _select_variable_keys
from cellestial.util.utilities import _categorical_scale

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData
    from cytoplex import Atlas
    from ggrust.plot.core import FeatureSpec, PlotSpec
    from mudata import MuData


def bar(
    data: AnnData | MuData | Atlas,
    mapping: FeatureSpec,
    *,
    axis: Literal[0, 1] | None = None,
    variable_keys: Sequence[str] | None = None,
    observation_id_column: str = "Barcode",
    variable_id_column: str = "Variable",
    include_dimensions: bool | int = False,
    interactive: bool = False,
    geom_color: str | None = None,
    geom_fill: str | None = None,
    **geom_kwargs,
) -> PlotSpec:
    """
    Bar Plot.

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        The single-cell data object.
    mapping : FeatureSpec | None, default=None
        Aesthetic mappings for the plot, the result of `aes()`.
    axis : {0,1} | None, default=None
        axis of the data, 0 for observations and 1 for variables.
    variable_keys : str | Sequence[str] | None, default=None
        Variable keys to add to the DataFrame. If None, no additional keys are added.
    observation_id_column : str, default='Barcode'
        The name of the observations column.
    variable_id_column : str, default='Variable'
        Name for the variables index column.
    include_dimensions : bool | int, default=False
        Whether to include dimensions in the DataFrame.
        Providing an integer will limit the number of dimensions to given number.
    interactive : bool, default=False
        Whether to make the plot interactive.
    geom_color : str | None, default=None
        Border color for all bars in the bar plot.
    geom_fill : str | None, default=None
        Fill color for all bars in the bar plot. To fill by a column, map it in `mapping`.
    **geom_kwargs
        Additional parameters for the `geom_bar` layer.
        For more information on geom_bar parameters, see:
        https://lets-plot.org/python/pages/api/lets_plot.geom_bar.html

    Returns
    -------
    PlotSpec
        Bar plot.

    Examples
    --------
    .. jupyter-execute::

        from ggrust import *

        import cellestial as cl
        import scanpy as sc

        data = cl.datasets.bone_marrow()

        p1 = (
            cl.bar(data, mapping=aes('leiden', fill='predicted_doublet'))
            + scale_fill_brewer(palette='Set2', direction=-1)
        )
        p1

    Example 2

    .. jupyter-execute::

        from ggrust import *

        import cellestial as cl
        import scanpy as sc

        data = cl.datasets.bone_marrow()

        p2 = (
            cl.bar(data, mapping=aes('cell_type_lvl1', fill='leiden'))
            + scale_fill_brewer(palette='Set2')
        )
        p2

    """
    _reject_constant_color_fill(geom_kwargs, function="bar", hint=_MAPPING_COLOR_HINT)
    _reject_constant_over_mapping(
        geom_color=geom_color,
        geom_fill=geom_fill,
        mapped_by={
            aesthetic: f"`mapping` column {column!r}"
            for aesthetic, column in mapping.as_dict().items()
            if aesthetic in ("color", "fill")
        },
    )
    keys = [v for v in mapping.as_dict().values() if v is not None]
    if variable_keys is None:
        variable_keys = _select_variable_keys(data, keys)
    else:
        variable_keys = list(variable_keys)
        variable_keys.extend(_select_variable_keys(data, keys))

    axis = _determine_axis(data=data, keys=keys) if axis is None else axis
    # BUILD: the bar plot
    br = baseplot(
        data=data,
        mapping=None,
        axis=axis,
        variable_keys=variable_keys,
        observation_id_column=observation_id_column,
        variable_id_column=variable_id_column,
        include_dimensions=include_dimensions,
    ) + geom_bar(mapping=mapping, color=geom_color, fill=geom_fill, **geom_kwargs)

    # HANDLE: categories share the colors of the embedding plots
    fill = mapping.as_dict().get("fill")
    frame = br.data
    if isinstance(frame, pl.DataFrame) and isinstance(fill, str) and fill in frame.columns:
        series = frame[fill]
        if series.dtype in (pl.Categorical, pl.Enum, pl.String, pl.Boolean):
            br += _categorical_scale(series, "fill")

    if interactive:
        br += ggtb(size_zoomin=-1)

    return br
