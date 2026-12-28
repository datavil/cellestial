from __future__ import annotations

__lazy_modules__ = ["anndata", "ggrust", "ggrust.plot.core", "mudata"]

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import polars as pl
from anndata import AnnData
from ggrust import (
    aes,
    element_text,
    geom_path,
    geom_text,
    gggrid,
    ggplot,
    ggtb,
    ggtitle,
    labs,
    scale_color_gradient,
    scale_y_continuous,
    theme,
    theme_bw,
)
from ggrust.plot.core import FeatureSpec, LayerSpec
from mudata import MuData

from cellestial.single.differential.utilities import (
    _build_markers_frame,
    _check_distinct_columns,
    _reject_renamed_ranking_key,
    _reject_table_arguments,
    _resolve_table_columns,
    _unsupported_results_type,
)
from cellestial.util.errors import (
    InvalidArgumentError,
    InvalidArgumentTypeError,
)
from cellestial.util.utilities import (
    _check_ranked_column,
    _is_atlas,
    _ranking_source,
)

if TYPE_CHECKING:
    from cytoplex import Atlas
    from ggrust.plot.subplots import SupPlotsSpec


def markers(
    data: AnnData | MuData | Atlas | pl.DataFrame,
    *,
    group_by: str | None = None,
    groups: Sequence[str] | None = None,
    modality: str | None = None,
    ranking_key: str = "rank_genes_groups",
    n_genes: int = 20,
    mapping: FeatureSpec | None = None,
    text_color: str = "#1f1f1f",
    text_size: float = 4.0,
    fontface: str = "bold",
    angle: float = 90.0,
    rank_color: bool = False,
    line: bool = False,
    line_color: str = "#3f3f3f",
    line_size: float = 0.4,
    line_alpha: float = 0.6,
    line_kwargs: dict | None = None,
    variable_column: str | None = None,
    score_column: str | None = None,
    rank_column: str = "rank",
    group_column: str = "group",
    interactive: bool = False,
    # multi plot args
    share_labels: bool = True,
    share_axis: bool = False,
    layers: Sequence[FeatureSpec | LayerSpec] | FeatureSpec | LayerSpec | None = None,
    # grid args
    ncol: int | None = 3,
    sharex: str | None = None,
    sharey: str | None = None,
    widths: list[float] | None = None,
    heights: list[float] | None = None,
    hspace: float | None = None,
    vspace: float | None = None,
    fit: bool | None = None,
    align: bool | None = None,
    guides: str = "auto",
    **geom_kwargs,
) -> SupPlotsSpec:
    """
    Grid of ranked genes per group.

    Parameters
    ----------
    data : AnnData | MuData | Atlas | polars.DataFrame
        The single-cell data object holding the precomputed differential
        expression ranking, an Atlas to rank, or a table of results with one
        row per gene (and group). `variable_column`, `score_column` and
        `group_column` name the columns of a table.
    group_by : str | None, default=None
        Observation column to rank the genes by. Required for an Atlas, which
        stores no ranking. With a stored ranking it can be omitted, and must be
        the column the ranking was computed for.
    groups : Sequence[str] | None, default=None
        Subset of groups to plot, one panel per group. `None` keeps all
        groups in their stored order. Leave it out for a table without a
        column of groups, which is one comparison.
    modality : str | None, default=None
        Which modality's stored analysis results to use. Required for a
        multimodal object holding more than one modality, and not accepted
        otherwise.
    ranking_key : str, default='rank_genes_groups'
        The key under which the precomputed ranking is stored on `data`.
    n_genes : int, default=20
        Number of top genes to show per panel. A table may hold fewer, then all
        are shown.
    mapping : FeatureSpec | None, default=None
        Additional aesthetic mappings, the result of `aes()`. Merged on top of
        the default `aes(x=rank, y=score, label=variable)`.
    text_color : str, default='#1f1f1f'
        Color of the gene-name text.
    text_size : float, default=4.0
        Size of the gene-name text.
    fontface : str, default='bold'
        Font face of the gene-name text (e.g. 'plain', 'bold', 'italic').
    angle : float, default=90.0
        Rotation angle of the gene-name text, in degrees.
    rank_color : bool, default=False
        Whether to color the gene-name text by rank. When True, the best-ranked
        gene is pure red, fading toward light gray for the lowest-ranked.
    line : bool, default=False
        Whether to draw a dashed path connecting the genes' `(rank, score)`
        points, showing the score decay across the ranking.
    line_color : str, default='#3f3f3f'
        Color of the dashed score-curve line.
    line_size : float, default=0.4
        Size (thickness) of the dashed score-curve line.
    line_alpha : float, default=0.6
        Alpha (opacity) of the dashed score-curve line.
    line_kwargs : dict | None, default=None
        Additional parameters passed to the score-curve `geom_path` layer.
    variable_column : str | None, default=None
        Column of a table that holds the gene/feature names, 'name' by default.
        For other data, the output column name, 'variable' by default.
    score_column : str | None, default=None
        Column of a table that holds the scores to rank by, 'statistic' by
        default. For other data, the output column name, 'score' by default.
    rank_column : str, default='rank'
        Output column name for the per-group rank index (0-based).
    group_column : str, default='group'
        Column of a table that holds the groups. A table without a 'group'
        column is one comparison. For other data, the output column name.
    interactive : bool, default=False
        Whether to make the plot interactive.
    share_labels : bool, default=True
        Whether to collect identical axis titles into one per run of plots along a
        row or column.
    share_axis : bool, default=False
        Whether to keep one axis per run of neighbouring plots whose axes are
        identical (same range, or shared through `sharex` / `sharey`).
    layers : Sequence[FeatureSpec|LayerSpec] | FeatureSpec | LayerSpec | None, default=None
        Layers to add to all the plots in the grid.
    ncol : int, default=3
        Number of columns in grid, capped at the number of groups.
        If None, shows plots horizontally, in one row.
    sharex, sharey : str | None, default=None
        Controls sharing of axis limits between subplots in the grid.
        See :func:`ggrust.gggrid`.
    widths : list[float], default=None
        Relative width of each column of the grid.
    heights : list[float], default=None
        Relative height of each row of the grid.
    hspace, vspace : float | None, default=None
        Cell horizontal/vertical spacing in px.
    fit : bool, default=None
        Whether to stretch each plot to match the aspect ratio of its cell.
    align : bool, default=None
        Whether to align inner areas of plots.
    guides : str, default='auto'
        How guides (legends/colorbars) should be treated in the layout.
        See :func:`ggrust.gggrid`.
    **geom_kwargs
        Additional parameters for the `geom_text` layer of each panel.

    Returns
    -------
    SupPlotsSpec
        Grid of ranked-genes panels, one per group.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.
    UnknownParameterError
        If `key` is passed (renamed to `ranking_key`).
    KeyNotFoundError
        If the ranking result, a requested group or a named column of a table
        is missing.
    EmptySelectionError
        If `groups` is an empty sequence, or a table has no rows or no groups.
    InvalidArgumentError
        If `ncol` is below 1, `groups` is passed for a table without a column of
        groups, an argument that chooses a ranking is passed with a table, or two
        parameters name the same column of a table.
    InvalidArgumentTypeError
        If the scores of a table are not numbers.
    ValueError
        If `n_genes` is out of range.
    TypeError
        If `groups` is neither a Sequence of strings nor None.

    Notes
    -----
    Builds one panel per group from a precomputed ranking, placing the top
    `n_genes` gene names as text at their `(rank, score)` position. Each
    panel is titled `"{group} vs. rest"`.

    The genes of a table are ranked by score, highest first, whatever the order
    of its rows. Rows without a finite score (null or NaN) are left out. A table
    does not say what each group was compared with, so its panels are titled
    with the group alone, and one comparison has no title.

    Examples
    --------
    A simple grid of ranked genes per group, with optional score-curve lines.

    .. jupyter-execute::

        import scanpy as sc

        import cellestial as cl

        data = sc.datasets.pbmc68k_reduced()

        cl.markers(data, line=True)

    Color the gene names by rank.

    .. jupyter-execute::

        cl.markers(data, rank_color=True)

    Select a subset of groups.

    .. jupyter-execute::

        cl.markers(
            data,
            groups=["CD14+ Monocyte", "CD4+/CD25 T Reg", "CD4+/CD45RO+ Memory", "CD34+"],
            ncol=2,
            rank_color=True,
        )

    A table of results.

    .. jupyter-execute::

        import polars as pl

        table = pl.DataFrame(
            {
                "group": ["B", "B", "B", "T", "T", "T"],
                "name": ["CD79A", "MS4A1", "CD74", "CD3D", "IL32", "LTB"],
                "statistic": [21.5, 17.2, 15.9, 25.1, 20.3, 14.8],
            }
        )

        cl.markers(table)

    """
    # HANDLE: Data types
    if not isinstance(data, (AnnData, MuData, pl.DataFrame)) and not _is_atlas(data):
        raise _unsupported_results_type(data)
    _reject_renamed_ranking_key(geom_kwargs, "markers")
    if groups is not None and (not isinstance(groups, Sequence) or isinstance(groups, str)):
        received = (
            f"the string {groups!r}" if isinstance(groups, str) else f"`{type(groups).__name__}`"
        )
        msg = (
            f"`groups` must be a sequence of group names or None, got {received}. "
            "Pass a list of groups, or None for all groups."
        )
        raise InvalidArgumentTypeError(msg)

    if ncol is not None and ncol < 1:
        msg = f"`ncol` must be >= 1 or None, got {ncol}. Pass None to put every panel in one row."
        raise InvalidArgumentError(msg)

    if isinstance(data, pl.DataFrame):
        _reject_table_arguments(
            modality=modality,
            group_by=group_by,
            ranking_key=None if ranking_key == "rank_genes_groups" else ranking_key,
        )
        columns = _resolve_table_columns(
            data,
            {
                "variable_column": (variable_column, "name"),
                "score_column": (score_column, "statistic"),
            },
        )
        _check_distinct_columns(
            {**columns, "rank_column": rank_column, "group_column": group_column}
        )
        variable_column, score_column = columns["variable_column"], columns["score_column"]
        results, local_group_by = data, None
    else:
        variable_column = "variable" if variable_column is None else variable_column
        score_column = "score" if score_column is None else score_column
        # Stored analysis results live inside a single modality.
        results, local_group_by = _ranking_source(
            data, modality, group_by, ranking_key=ranking_key
        )

    # BUILD: long-form frame via the helper
    frame, selected_groups, ranked_by = _build_markers_frame(
        data=results,
        ranking_key=ranking_key,
        n_genes=n_genes,
        groups=groups,
        variable_column=variable_column,
        score_column=score_column,
        rank_column=rank_column,
        group_column=group_column,
    )
    _check_ranked_column(local_group_by, ranked_by, ranking_key=ranking_key)
    # Fewer groups than columns would leave the extra columns blank.
    if ncol is not None:
        ncol = min(ncol, len(selected_groups))

    # DEFINE: mapping with defaults
    _mapping = {
        "x": rank_column,
        "y": score_column,
        "label": variable_column,
    }
    if rank_color:
        _mapping["color"] = rank_column
    if mapping is not None:
        _mapping.update(mapping.as_dict())

    # BUILD: one panel per group
    plots = []
    for group in selected_groups:
        # One comparison has no group, so its label is null.
        group_frame = frame.filter(pl.col(group_column).eq_missing(pl.lit(group)))
        plot = ggplot(group_frame)

        # ADD: optional dashed score-curve path (drawn under the text)
        if line:
            _line_kwargs: dict[str, Any] = {
                "color": line_color,
                "size": line_size,
                "alpha": line_alpha,
                "linetype": "dashed",
            } | (line_kwargs or {})
            plot += geom_path(aes(x=rank_column, y=score_column), **_line_kwargs)

        # A constant `color=` would override the rank color aesthetic, so only
        # set it when not coloring by rank.
        _text_color: dict[str, Any] = {} if rank_color else {"color": text_color}
        plot += geom_text(
            aes(**_mapping),
            size=text_size,
            fontface=fontface,
            angle=angle,
            **_text_color,
            **geom_kwargs,
        )
        if rank_color:
            # rank 0 (best) is pure red, fading toward light gray for the rest.
            plot += scale_color_gradient(low="#ff0000", high="#e6e6e6")
        # Gene names run vertically (8-10 chars), so expand the y range to keep
        # the top- and bottom-most labels from being clipped.
        plot += scale_y_continuous(expand=[0.25, 0.0])
        plot += labs(x="ranking", y="score")
        if group is not None:
            title = group if isinstance(data, pl.DataFrame) else f"{group} vs. rest"
            plot += ggtitle(title)
        plot += theme(
            plot_title=element_text(size=11, hjust=0.5),
            legend_position="none",
        )

        # handle the layers
        if layers is not None:
            if isinstance(layers, (FeatureSpec, LayerSpec)):
                layers = [layers]
            for layer in layers:
                plot += layer

        plots.append(plot)

    grid = (
        gggrid(
            plots,
            ncol=ncol,
            sharex=sharex,
            sharey=sharey,
            widths=widths,
            heights=heights,
            hspace=hspace,
            vspace=vspace,
            fit=fit,
            align=align,
            axes="collect" if share_axis else None,
            axis_titles="collect" if share_labels else None,
            guides=guides,
        )
        + theme_bw()
    )

    if interactive:
        grid += ggtb(size_zoomin=-1)

    return grid
