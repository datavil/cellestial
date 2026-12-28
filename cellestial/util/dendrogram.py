from __future__ import annotations

__lazy_modules__ = [
    "anndata",
    "ggrust",
    "ggrust.plot.core",
    "numpy",
    "pandas",
    "scipy.cluster.hierarchy",
    "scipy.sparse",
    "scipy.spatial.distance",
]

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import polars as pl
from anndata import AnnData
from ggrust import (
    ClusterTree,
    coord_cartesian,
    coord_fixed,
    element_line,
    guide_axis_dendro,
    scale_y_dendro,
    theme,
)
from ggrust.plot.core import FeatureSpec
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.sparse import issparse
from scipy.spatial.distance import squareform

from cellestial.util.errors import (
    DendrogramMismatchError,
    InvalidArgumentError,
    KeyNotFoundError,
    _unsupported_data_type,
)
from cellestial.util.utilities import _warn

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

# geom line widths are drawn at `size * 2.2` px, theme lines at `size` px;
# scaling keeps `dendrogram_size` in the geom units of the former path layer.
_GEOM_LINE_UNIT = 2.2

# Data with at most this many variables is clustered by them, not by its PCA (as in scanpy).
_MAX_DIRECT_VARIABLES = 50


def _cluster_groups(
    values: Any, groups: pd.Series, *, group_by: str, representation: str
) -> dict[str, Any]:
    """
    Cluster groups of observations by the correlation of their mean values.

    Parameters
    ----------
    values : Any
        Matrix of observations by features, dense or sparse, in memory or on disk.
    groups : pd.Series
        Categorical group of each observation. Missing groups are left out.
    group_by : str
        Name of the grouping column.
    representation : str
        Name of `values`, recorded in the result.

    Returns
    -------
    dict[str, Any]
        The clustering, in the structure `scanpy.tl.dendrogram` stores.

    Raises
    ------
    InvalidArgumentError
        If fewer than two groups have cells, or a correlation is undefined.

    Notes
    -----
    Follows the defaults of `scanpy.tl.dendrogram`: Pearson correlation of the
    group means and complete linkage on one minus the correlation.
    """
    categories = groups.cat.categories
    codes = groups.cat.codes.to_numpy()
    n_present = len(np.unique(codes[codes >= 0]))
    if n_present < 2:
        msg = (
            f"A dendrogram needs at least two groups, but `{group_by}` has "
            f"{n_present} with cells. Set `dendrogram=False`."
        )
        raise InvalidArgumentError(msg)

    means = []
    for code in range(len(categories)):
        block = values[np.flatnonzero(codes == code)]
        # In double precision (a single-precision sum drifts over many cells),
        # and without the missing values.
        if issparse(block):
            block = block.tocoo()
            missing = np.isnan(block.data)
            sums = np.bincount(
                block.col, weights=np.where(missing, 0, block.data), minlength=block.shape[1]
            )
            n_missing = np.bincount(block.col[missing], minlength=block.shape[1])
            mean = sums / (block.shape[0] - n_missing)
        else:
            mean = np.nanmean(block, axis=0, dtype=np.float64)
        means.append(np.asarray(mean).ravel())

    correlation = pd.DataFrame(np.array(means).T).corr().clip(-1, 1).to_numpy()
    if not np.isfinite(correlation).all():
        msg = (
            f"Cannot compute a dendrogram for `{group_by}`: the groups are compared by the "
            f"correlation of their mean values in `{representation}`, which is undefined for a "
            "group whose means are all equal or missing.\n"
            "Use data with more variables, precompute the dendrogram, or set `dendrogram=False`."
        )
        raise InvalidArgumentError(msg)
    tree = linkage(squareform(1 - correlation), method="complete")
    drawing = dendrogram(tree, labels=list(categories), no_plot=True)
    return {
        "linkage": tree,
        "groupby": [group_by],
        "use_rep": representation,
        "cor_method": "pearson",
        "linkage_method": "complete",
        "categories_ordered": drawing["ivl"],
        "categories_idx_ordered": drawing["leaves"],
        "dendrogram_info": drawing,
        "correlation_matrix": correlation,
    }


def _dendrogram_info(
    data: AnnData,
    group_by: str,
    *,
    use_key: str | None = None,
) -> dict:
    """
    Get or compute the dendrogram of `group_by` stored in `data.uns`.

    Notes
    -----
    The groups are compared by their mean PCA position, or by the variables
    themselves when there are at most 50 or no PCA is stored.
    """
    if not isinstance(data, AnnData):
        raise _unsupported_data_type(data, AnnData)
    key = use_key if use_key is not None else f"dendrogram_{group_by}"
    if key not in data.uns:
        if group_by not in data.obs.columns:
            # Reached when a multimodal object groups by a container-level
            # column that the selected modality does not carry.
            msg = (
                f"Cannot compute a dendrogram for `{group_by}`: it is not an "
                "observation column of the data the dendrogram is computed from.\n"
                "Precompute the dendrogram, or group by a column that data carries."
            )
            raise KeyNotFoundError(msg)
        counts = data.obs[group_by].value_counts()
        unused = [str(category) for category, count in counts.items() if count == 0]
        if unused:
            msg = (
                f"Cannot compute a dendrogram for `{group_by}`: categories with no cells: "
                f"{unused}.\nRemove the unused categories, or precompute the dendrogram."
            )
            raise DendrogramMismatchError(msg)
        many_variables = data.n_vars > _MAX_DIRECT_VARIABLES
        if many_variables and "X_pca" in data.obsm:
            representation, values = "X_pca", np.asarray(data.obsm["X_pca"])
        elif data.X is None:
            msg = (
                f"Cannot compute a dendrogram for `{group_by}`: the data has no expression matrix.\n"
                "Precompute the dendrogram, or set `dendrogram=False`."
            )
            raise KeyNotFoundError(msg)
        else:
            representation, values = "X", data.X
            if many_variables:
                _warn(
                    f"The data has no PCA, so the dendrogram of `{group_by}` compares the groups "
                    f"by all {data.n_vars} variables. Compute a PCA first to compare them by it."
                )
        data.uns[key] = _cluster_groups(
            values,
            pd.Series(data.obs[group_by], dtype="category"),
            group_by=group_by,
            representation=representation,
        )
    return data.uns[key]


def _get_dendrogram_tree(
    data: AnnData,
    group_by: str,
    *,
    use_key: str | None = None,
) -> ClusterTree:
    """
    Get or compute the dendrogram of `group_by` as a ggrust tree.

    Leaves are labelled by category; the tree's order is the stored
    `categories_ordered`.
    """
    dendro = _dendrogram_info(data, group_by, use_key=use_key)
    # Linkage leaf `i` is category `i`; recover the categories from the stored order.
    labels = [""] * len(dendro["categories_ordered"])
    for index, category in zip(
        dendro["categories_idx_ordered"], dendro["categories_ordered"], strict=True
    ):
        labels[index] = str(category)
    return ClusterTree.from_linkage(dendro["linkage"], labels)


def _dendrogram_y_axis(
    tree: ClusterTree,
    *,
    limits: list[float],
    fixed: bool = False,
    leaf_levels: dict[str, list[str]] | None = None,
    breaks: list[str] | None = None,
    labels: list[str] | None = None,
) -> FeatureSpec:
    """
    Order the y-axis by `tree` and draw it right of the panel, as scanpy does.

    Layers keep numeric y positions: level `i` of the axis sits at `i`. Without
    `leaf_levels` the levels are the tree's leaves; with it, each leaf covers
    its run of levels (the rows of a group). `limits` replace the continuous
    scale's limits (the tree fixes the levels); `fixed` keeps the square cells
    `geom_raster` plots default to. `breaks` and `labels` pick and name levels.
    """
    coord = coord_fixed(ylim=limits) if fixed else coord_cartesian(ylim=limits)
    scale = scale_y_dendro(
        tree,
        breaks=breaks,
        labels=labels,
        expand=[0, 0],
        guide=guide_axis_dendro(side="opposite"),
        leaf_levels=leaf_levels,
    )
    return scale + coord


def _dendrogram_line_theme(
    *, color: str, size: float, axis: Literal["x", "y"] = "y"
) -> FeatureSpec:
    """Style the `axis` tree, drawn with its tick line; zero-length ticks stay hidden."""
    line = element_line(color=color, size=size * _GEOM_LINE_UNIT)
    if axis == "x":
        return theme(axis_ticks_x=line, axis_ticks_length_x=0)
    return theme(axis_ticks_y=line, axis_ticks_length_y=0)


def _get_dendrogram(
    data: AnnData,
    group_by: str,
    *,
    use_key: str | None = None,
) -> tuple[list[str], pl.DataFrame]:
    """Get or compute the dendrogram for `group_by` and extract paths."""
    if isinstance(data, AnnData):
        dendro = _dendrogram_info(data, group_by, use_key=use_key)
        categories_ordered = [str(category) for category in dendro["categories_ordered"]]
        dendro_info = dendro["dendrogram_info"]

        icoord = np.array(dendro_info["icoord"])
        dcoord = np.array(dendro_info["dcoord"])

        # scipy places leaves at 5, 15, 25, ... → normalize to 0, 1, 2, ...
        icoord = (icoord - 5) / 10

        max_height = dcoord.max()
        if max_height > 0:
            dcoord = dcoord / max_height

        path_x, path_y, path_group = [], [], []
        for i in range(len(icoord)):
            for j in range(icoord.shape[1]):
                path_x.append(float(icoord[i][j]))
                path_y.append(float(dcoord[i][j]))
                path_group.append(i)
        paths = pl.DataFrame({"x": path_x, "y": path_y, "group": path_group})
    else:
        raise _unsupported_data_type(data, AnnData)

    return categories_ordered, paths


def _get_dendrogram_path_frame(
    paths: pl.DataFrame,
    *,
    n_x: int,
    n_groups: int,
    group_centers: list[float],
    dendrogram_ratio: float = 0.15,
) -> pl.DataFrame:
    """Map normalized dendrogram paths into plot coordinates (right side along y-axis)."""
    y_dendrogram_size = n_x * dendrogram_ratio
    leaf_xp = np.arange(n_groups, dtype=float)
    plot_y = np.interp(paths["x"].to_numpy(), leaf_xp, group_centers)
    return pl.DataFrame(
        {
            "x": (n_x - 0.5) + paths["y"].to_numpy() * y_dendrogram_size,
            "y": plot_y,
            "group": paths["group"],
        }
    )


def _check_dendrogram_groups(
    dendrogram_groups: Sequence[str],
    data_groups: Iterable[str],
    *,
    group_by: str,
    require_all: bool,
) -> None:
    """
    Raise when the dendrogram's groups do not cover the groups in the data.

    Notes
    -----
    Groups in the data but not in the dendrogram always raise. With `require_all`,
    dendrogram groups with no cells in the data raise too (plots that draw one row
    per cell cannot place them).
    """
    data_groups = set(data_groups)
    missing = sorted(data_groups.difference(dendrogram_groups))
    if missing:
        msg = (
            f"The dendrogram for `group_by={group_by!r}` lacks groups in the data: {missing}. "
            "It was likely computed on other data, or on a same-named column with "
            "different groups (e.g. a modality's own column of a multimodal object); "
            "recompute it on this data, or set `dendrogram=False`."
        )
        raise DendrogramMismatchError(msg)
    absent = [group for group in dendrogram_groups if group not in data_groups]
    if require_all and absent:
        msg = (
            f"The dendrogram for `group_by={group_by!r}` includes groups with no cells "
            f"in the data: {absent}. It was likely computed before the data was "
            "subset, or on a same-named column with different groups (e.g. a "
            "modality's own column of a multimodal object); recompute it on this "
            "data, or set `dendrogram=False`."
        )
        raise DendrogramMismatchError(msg)
