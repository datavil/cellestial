from __future__ import annotations

__lazy_modules__ = ["anndata", "ggrust", "ggrust.plot.core", "mudata"]

from difflib import get_close_matches
from typing import TYPE_CHECKING, Literal

from anndata import AnnData
from ggrust import (
    aes,
    geom_point,
    ggplot,
    ggtb,
    labs,
)
from ggrust.plot.core import FeatureSpec
from mudata import MuData

from cellestial.frames import build_frame
from cellestial.layers.utilities import (
    _MAPPING_COLOR_HINT,
    _reject_constant_color_fill,
    _reject_constant_over_mapping,
)
from cellestial.themes import _THEME_SCATTER
from cellestial.util import (
    _collect_aes_columns,
    _determine_axis,
    _drop_nonfinite_rows,
    _resolve_tooltips,
    _select_variable_keys,
    _validate_tooltips,
)
from cellestial.util.errors import KeyNotFoundError, _unsupported_data_type
from cellestial.util.utilities import _container, _is_atlas, _mapped_categorical_scales

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cytoplex import Atlas
    from ggrust.plot.core import PlotSpec
    from polars import DataFrame


def _observation_embeddings_cover(
    data: AnnData | MuData | Atlas, feature_keys: Sequence[str]
) -> bool:
    """Whether `data` holds observation embeddings and every key is an observation column or variable."""
    if isinstance(data, (AnnData, MuData)):
        return bool(data.obsm) and all(
            key in data.obs.columns or key in data.var_names for key in feature_keys
        )
    if _is_atlas(data):
        container = _container(data)
        columns = container.observation_columns()
        return bool(container.observation_embedding_widths()) and all(
            key in columns or container.owns_variable(key) for key in feature_keys
        )
    raise _unsupported_data_type(data, AnnData, MuData, "Atlas")


def xyplot(
    data: AnnData | MuData | Atlas,
    x: str,
    y: str,
    *,
    frame: DataFrame | None = None,
    mapping: FeatureSpec | None = None,
    axis: Literal[0, 1] | None = None,
    add_keys: Sequence[str] | str | None = None,
    tooltips: Literal["none"] | Sequence[str] | FeatureSpec | None = None,
    interactive: bool = False,
    observation_id_column: str = "Barcode",
    variable_id_column: str = "Variable",
    include_dimensions: bool | int = False,
    geom_color: str | None = None,
    geom_fill: str | None = None,
    **geom_kwargs,
) -> PlotSpec:
    """
    Scatter Plot.

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        The single-cell data object.
    x : str
        The key for the x-axis.
    y : str
        The key for the y-axis.
    frame : DataFrame | None, default=None
        A prebuilt frame to plot from. If provided, the frame is used directly and
        building from `data` is skipped. Must contain the `x`, `y` and mapping columns.
    mapping : FeatureSpec | None, default=None
        Additional aesthetic mappings for the plot, the result of `aes()`.
    axis : {0,1} | None, default=None
        axis of the data, 0 for observations and 1 for variables.
    add_keys : str | Sequence[str] | None, default=None
        Extra metadata columns or variable names to materialise into the frame,
        on top of those inferred from `mapping` and `tooltips`.
    tooltips: {'none'} | Sequence[str] | FeatureSpec | None, default=None
        Tooltips to show when hovering over the geom.
        Accepts Sequence[str] or result of `layer_tooltips()` for more complex tooltips.
        Use 'none' to disable tooltips.
    interactive : bool, default=False
        Whether to make the plot interactive.
    observation_id_column : str, default='Barcode'
        The name to give to barcode (or index) column in the dataframe.
    variable_id_column : str, default='Variable'
        The name to give to variable index column in the dataframe.
    include_dimensions : bool | int, default=False
        Whether to include dimensions in the DataFrame.
        Providing an integer will limit the number of dimensions to given number.
    geom_color : str | None, default=None
        Color for all points in the plot. To color by a column, map it in `mapping`.
    geom_fill : str | None, default=None
        Fill color for all points in the plot (filled shapes 21 to 25 only).
    **geom_kwargs
        Additional parameters for the `geom_point` layer.
        For more information on geom_point parameters, see:
        https://lets-plot.org/python/pages/api/lets_plot.geom_point.html

    Returns
    -------
    PlotSpec
        Scatter plot.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.
    KeyNotFoundError
        If `x` or `y` is not a column of the built frame (e.g. an embedding
        component the embedding does not have).

    Examples
    --------
    xyplot requires x and y values to be provided directly.

    .. jupyter-execute::

        import scanpy as sc
        from ggrust import *

        import cellestial as cl

        data = cl.datasets.bone_marrow()

        cl.xyplot(
            data,
            x="n_genes_by_counts",
            y="pct_counts_in_top_50_genes",
            geom_color="grey",
            alpha=0.6,
        )

    xyplot also supports customization of aesthetics via mapping.

    .. jupyter-execute::

        import scanpy as sc
        from ggrust import *

        import cellestial as cl

        data = cl.datasets.bone_marrow()

        cl.xyplot(
            data,
            x="n_genes_by_counts",
            y="pct_counts_in_top_50_genes",
            mapping=aes(color="cell_type_lvl1"),
            alpha=0.6,
        ) + scale_color_viridis()

    Faceting by categorical data is also possible.

    .. jupyter-execute::

        import scanpy as sc
        from ggrust import *

        import cellestial as cl

        data = cl.datasets.bone_marrow()

        cl.xyplot(
            data,
            x="n_genes_by_counts",
            y="pct_counts_in_top_50_genes",
            mapping=aes(color="cell_type_lvl1"),
            alpha=0.6,
        ) + scale_color_viridis() + facet_wrap("cell_type_lvl1")


    """
    # Handling Data types
    if not isinstance(data, (AnnData, MuData)) and not _is_atlas(data):
        raise _unsupported_data_type(data, AnnData, MuData, "Atlas")

    # HANDLE: mapping
    _mapping = aes(x=x, y=y)
    if mapping is None:
        mapping = _mapping
    elif isinstance(mapping, FeatureSpec):
        merged = _mapping.as_dict() | mapping.as_dict()
        mapping = aes(**merged)

    _reject_constant_color_fill(geom_kwargs, function="xyplot", hint=_MAPPING_COLOR_HINT)
    _reject_constant_over_mapping(
        geom_color=geom_color,
        geom_fill=geom_fill,
        mapped_by={
            aesthetic: f"`mapping` column {column!r}"
            for aesthetic, column in mapping.as_dict().items()
            if aesthetic in ("color", "fill")
        },
    )

    # Determine variable keys
    keys = [key for key in mapping.as_dict().values() if key is not None]
    variable_keys = _select_variable_keys(data=data, keys=keys)
    # include dimensions if a dimensional key provided
    feature_keys = [key for key in keys if not key.startswith("X_")]
    has_dimensions = len(feature_keys) != len(keys)
    if has_dimensions:
        include_dimensions = True

    # BUILD: the dataframe
    if axis is None:
        observation_dimensions = bool(include_dimensions) and _observation_embeddings_cover(
            data, feature_keys
        )
        axis = (
            0
            if (has_dimensions and not feature_keys) or observation_dimensions
            else _determine_axis(data=data, keys=feature_keys)
        )
    if isinstance(add_keys, str):
        add_keys = [add_keys]
    metadata_columns: list[str] = []
    _collect_aes_columns(
        data,
        keys=[*(add_keys or [])],
        mapping=mapping,
        metadata_columns=metadata_columns,
        variable_keys=variable_keys,
        axis=axis,
    )

    # HANDLE: tooltips
    tooltips = _resolve_tooltips(
        tooltips,
        data=data,
        variable_keys=variable_keys,
        defaults=keys,
        metadata_columns=metadata_columns,
        axis=axis,
    )

    if frame is None:
        observation_column_name = None if tooltips == "none" else observation_id_column
        variable_column_name = None if tooltips == "none" else variable_id_column
        frame = build_frame(
            data=data,
            variable_keys=variable_keys,
            axis=axis,
            observation_id_column=observation_column_name,
            variable_id_column=variable_column_name,
            include_dimensions=include_dimensions,
            metadata_columns=metadata_columns,
        )
    plotted = mapping.as_dict()  # `mapping` may override `x` / `y`
    for column in (plotted["x"], plotted["y"]):
        if column not in frame.columns:
            close_matches = get_close_matches(column, frame.columns, n=3)
            hint = f"; did you mean {close_matches}?" if close_matches else "."
            msg = (
                f"`{column}` not found in the plotted data{hint}\n"
                "Pass an observation or variable name, or an embedding component "
                "such as `X_UMAP1` (components are 1-based)."
            )
            raise KeyNotFoundError(msg)
    frame = _drop_nonfinite_rows(frame, [x, y])
    _validate_tooltips(tooltips, frame)

    # BUILD: the scatterplot
    scttr = (
        ggplot(data=frame)
        + geom_point(
            mapping=mapping,
            color=geom_color,
            fill=geom_fill,
            tooltips=tooltips,
            **geom_kwargs,
        )
        + labs(x=x, y=y)
        + _THEME_SCATTER
    )
    # HANDLE: categories share the colors of the embedding plots
    for scale in _mapped_categorical_scales(frame, mapping):
        scttr += scale

    if interactive:
        scttr += ggtb(size_zoomin=-1)

    return scttr
