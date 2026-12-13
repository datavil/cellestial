from __future__ import annotations

__lazy_modules__ = ["anndata", "ggrust", "mudata"]

from typing import TYPE_CHECKING, Literal

from anndata import AnnData
from ggrust import ggplot
from mudata import MuData

from cellestial.frames import build_frame
from cellestial.util import _determine_axis
from cellestial.util.errors import _unsupported_data_type
from cellestial.util.utilities import _is_atlas

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cytoplex._cytoplex import Atlas
    from ggrust.plot.core import FeatureSpec, PlotSpec


def plot(
    data: AnnData | MuData | Atlas,
    mapping: FeatureSpec | None = None,
    *,
    axis: Literal[0, 1] | None = None,
    variable_keys: Sequence[str] | None = None,
    observation_id_column: str = "Barcode",
    variable_id_column: str = "Variable",
    include_dimensions: bool | int = False,
) -> PlotSpec:
    """
    Base plot (for plots without data wrangling).

    Parameters
    ----------
    data : AnnData | MuData | Atlas
        The single-cell data object.
    mapping : FeatureSpec | None, default=None
        Aesthetic mappings for the plot, the result of `aes()`.
    axis : {0,1} | None, default=None
        axis of the data, 0 for observations and 1 for variables.
    variable_keys : Sequence[str] | None, default=None
        Variable keys to add to the DataFrame. If None, no additional keys are added.
    observation_id_column : str, default='Barcode'
        The name of the observations column.
    variable_id_column : str, default='Variable'
        Name for the variables index column.
    include_dimensions : bool | int, default=False
        Whether to include dimensions in the DataFrame.
        Providing an integer will limit the number of dimensions to given number.

    Returns
    -------
    PlotSpec
        Base ggplot object.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.

    Examples
    --------
    .. jupyter-execute::

        from ggrust import *

        import cellestial as cl
        import scanpy as sc

        data = cl.datasets.bone_marrow()

        p1 = (
            cl.plot(data, aes(x='cell_type_lvl1', y='n_genes'))
        )
        p1 # plot object without layers


    .. jupyter-execute::

        from ggrust import *

        import cellestial as cl
        import scanpy as sc

        data = cl.datasets.bone_marrow()

        p2 = (
            cl.plot(data, aes(x='cell_type_lvl1', y='n_genes'))
            + geom_violin(aes(fill='cell_type_lvl1'), scale='width')
            + geom_boxplot(width=0.2,outlier_size=0)
            + scale_fill_viridis()
        )
        p2

    """
    # Handling Data types
    if not isinstance(data, (AnnData, MuData)) and not _is_atlas(data):
        raise _unsupported_data_type(data, AnnData, MuData, "Atlas")

    # BUILD: the dataframe
    if mapping is not None:
        keys = [v for v in mapping.as_dict().values() if v is not None]
        axis = _determine_axis(data=data, keys=keys) if axis is None else axis
    frame = build_frame(
        data=data,
        variable_keys=variable_keys,
        axis=axis,
        observation_id_column=observation_id_column,
        variable_id_column=variable_id_column,
        include_dimensions=include_dimensions,
    )

    return ggplot(data=frame, mapping=mapping)
