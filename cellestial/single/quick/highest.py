from __future__ import annotations

__lazy_modules__ = ["anndata", "ggrust", "mudata"]

from typing import TYPE_CHECKING

import polars as pl
from anndata import AnnData
from ggrust import (
    aes,
    geom_boxplot,
    ggplot,
)
from mudata import MuData

from cellestial.frames import _highest_expressed_genes_frame
from cellestial.frames._container import _AtlasContainer
from cellestial.themes import _THEME_HIGHEST
from cellestial.util import _drop_nonfinite_rows
from cellestial.util.errors import InvalidArgumentError, _unsupported_data_type
from cellestial.util.utilities import (
    _container,
    _is_atlas,
)

if TYPE_CHECKING:
    from cytoplex import Atlas
    from ggrust.plot.core import FeatureSpec, PlotSpec


def highest_expressed_genes(
    data: AnnData | MuData | Atlas,
    n: int = 20,
    *,
    modality: str | None = None,
    mapping: FeatureSpec | None = None,
    threshold: float | None = None,
    value_column: str = "value",
    variable_column: str = "variable",
    geom_color: str = "#1f1f1f",
    size: float = 0.5,
    outlier_size: float = 0.2,
    outlier_alpha: float = 0.5,
    fatten: float = 1,
    **geom_kwargs,
) -> PlotSpec:
    """
    Highest Expressed Genes Plot.

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        The single-cell data object.
    n : int, default=20
        Number of top expressed genes to display, ranked by mean percentage across all cells.
    modality : str | None, default=None
        Which modality's stored analysis results to use. Required for a
        multimodal object holding more than one modality, and not accepted
        otherwise.
    mapping : FeatureSpec | None, default=None
        Additional aesthetic mappings for the plot, the result of `aes()`.
        Boxes are filled per gene by default; override with e.g. `aes(fill=...)`.
    threshold : float | None, default=None
        If provided, filters out rows where the value column is below the threshold.
    value_column : str, default='value'
        The name to give to the value column after unpivoting.
    variable_column : str, default='variable'
        The name to give to the variable column after unpivoting.
    geom_color : str, default='#1f1f1f'
        Border color for all boxes in the boxplot.
    size : float, default=0.5
        Line size of the boxplots.
    outlier_size : float, default=0.2
        Size of the outlier points.
    outlier_alpha : float, default=0.5
        Transparency of the outlier points.
    fatten : float, default=1
        Factor to fatten the median line.
    **geom_kwargs
        Additional parameters for the `geom_boxplot` layer.
        For more information on geom_boxplot parameters, see:
        https://lets-plot.org/python/pages/api/lets_plot.geom_boxplot.html

    Returns
    -------
    PlotSpec
        Highest expressed genes boxplot.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.
    InvalidArgumentError
        If `n` is smaller than 1, or if `color` is passed (use `geom_color`).

    Examples
    --------
    A simple Highest expressed genes boxplot.

    .. jupyter-execute::

        import scanpy as sc
        from ggrust import *

        import cellestial as cl

        data = cl.datasets.bone_marrow()

        cl.highest_expressed_genes(data,n=20)

    Customize the plot.

    .. jupyter-execute::

        import scanpy as sc
        from ggrust import *

        import cellestial as cl

        data = cl.datasets.bone_marrow()

        cl.highest_expressed_genes(
            data,
            n=10,
            outlier_size=0.1,
            outlier_alpha=0.2,
            outlier_shape=5)+scale_fill_viridis()


    """
    # Handling Data types
    if not isinstance(data, (AnnData, MuData)) and not _is_atlas(data):
        raise _unsupported_data_type(data, AnnData, MuData, "Atlas")
    # Stored analysis results live inside a single modality.
    if _is_atlas(data):
        _AtlasContainer(data).reject_modality(modality)
    else:
        data = _container(data).select_modality(modality)
    if "color" in geom_kwargs:
        msg = (
            f"`color={geom_kwargs['color']!r}` is not a parameter of `highest_expressed_genes`; the constant "
            "box border color is `geom_color`.\nPass `geom_color=...` instead "
            "(`color` / `fill` name columns, `geom_color` / `geom_fill` are constants)."
        )
        raise InvalidArgumentError(msg)
    if n < 1:
        msg = f"`n` must be at least 1 (the number of genes to show), got n={n}."
        raise InvalidArgumentError(msg)

    # HANDLE: mapping
    defaults = aes(x=variable_column, y=value_column, fill=variable_column).as_dict()
    if mapping is not None:
        defaults.update(mapping.as_dict())
    mapping = aes(**defaults)

    # get the top n highest expressed genes by mean percentage across all cells
    frame = _highest_expressed_genes_frame(data, n=n)
    genes = frame.columns

    frame = frame.unpivot(value_name=value_column, variable_name=variable_column)
    # keep the order of genes
    frame = frame.sort(
        pl.col(variable_column).cast(pl.Enum(genes)),
        descending=True,
    )

    # FILTER: keep finite values and apply threshold if provided
    frame = _drop_nonfinite_rows(frame, [value_column])
    frame = frame.filter(
        pl.col(value_column) >= threshold if threshold is not None else True,
    )

    # BUILD: boxplot
    bxplt = ggplot(frame)
    bxplt += geom_boxplot(
        mapping=mapping,
        color=geom_color,
        size=size,
        outlier_size=outlier_size,
        outlier_alpha=outlier_alpha,
        fatten=fatten,
        **geom_kwargs,
    )

    return bxplt + _THEME_HIGHEST
