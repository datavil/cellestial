from __future__ import annotations

__lazy_modules__ = ["ggrust"]

from typing import TYPE_CHECKING, Literal

# Data retrieval
from ggrust import (
    geom_point,
    ggtb,
)

from cellestial.layers.utilities import (
    _MAPPING_COLOR_HINT,
    _reject_constant_color_fill,
    _reject_constant_over_mapping,
)
from cellestial.single.base import plot as baseplot
from cellestial.util import _determine_axis, _select_variable_keys
from cellestial.util.utilities import _mapped_categorical_scales

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData
    from cytoplex import Atlas
    from ggrust.plot.core import FeatureSpec, PlotSpec
    from mudata import MuData


def scatter(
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
    Scatter Plot.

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

    Examples
    --------
    Scatter plot requires mapping of aesthetics.

    .. jupyter-execute::

        import scanpy as sc
        from ggrust import *

        import cellestial as cl

        data = cl.datasets.bone_marrow()

        cl.scatter(
            data,
            mapping=aes(x="n_genes_by_counts", y="pct_counts_in_top_50_genes"),
            geom_color="grey",
            alpha=0.6,
        )

    Further customization via color aesthetic.

    .. jupyter-execute::

        import scanpy as sc
        from ggrust import *

        import cellestial as cl

        data = cl.datasets.bone_marrow()


        cl.scatter(
            data,
            mapping=aes(x="n_genes_by_counts", y="pct_counts_in_top_50_genes", color="cell_type_lvl1"),
            alpha=0.6,
        ) + scale_color_viridis()

    Faceting by categorical data is also possible.

    .. jupyter-execute::

        import scanpy as sc
        from ggrust import *

        import cellestial as cl

        data = cl.datasets.bone_marrow()


        cl.scatter(
            data,
            mapping=aes(x="n_genes_by_counts", y="pct_counts_in_top_50_genes", color="cell_type_lvl1"),
            alpha=0.6,
        ) + scale_color_viridis() + facet_wrap("cell_type_lvl1")

    """
    _reject_constant_color_fill(geom_kwargs, function="scatter", hint=_MAPPING_COLOR_HINT)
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
    # BUILD: the scatter plot
    scttr = baseplot(
        data=data,
        mapping=None,
        axis=axis,
        variable_keys=variable_keys,
        observation_id_column=observation_id_column,
        variable_id_column=variable_id_column,
        include_dimensions=include_dimensions,
    ) + geom_point(mapping=mapping, color=geom_color, fill=geom_fill, **geom_kwargs)

    # HANDLE: categories share the colors of the embedding plots
    for scale in _mapped_categorical_scales(scttr.data, mapping):
        scttr += scale

    if interactive:
        scttr += ggtb(size_zoomin=-1)

    return scttr
