from __future__ import annotations

__lazy_modules__ = ["anndata", "ggrust", "ggrust.plot.core", "mudata", "numpy"]

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import polars as pl
from anndata import AnnData
from ggrust import (
    aes,
    geom_hline,
    geom_point,
    geom_text_repel,
    geom_vline,
    gggrid,
    ggplot,
    ggtb,
    labs,
    layer_tooltips,
    scale_color_manual,
)
from ggrust.plot.core import FeatureSpec, LayerSpec
from mudata import MuData

from cellestial.frames._container import _AtlasContainer
from cellestial.single.differential.utilities import (
    _GROUP_COLUMN,
    _build_volcano_frame,
    _check_distinct_columns,
    _reject_renamed_ranking_key,
    _reject_table_arguments,
    _resolve_pvalue_column,
    _resolve_table_columns,
    _unsupported_results_type,
)
from cellestial.themes import _THEME_SCATTER_BASE
from cellestial.util.errors import (
    EmptySelectionError,
    InvalidArgumentError,
    InvalidArgumentTypeError,
    _plural_type_message,
)
from cellestial.util.utilities import (
    _is_atlas,
    _modality_source,
)

# Default volcano palette: the cherry (up) and blue (down) of the bright dusk palette,
# medium-gray for non-significant.

if TYPE_CHECKING:
    from cytoplex import Atlas
    from ggrust.plot.core import PlotSpec
    from ggrust.plot.subplots import SupPlotsSpec


def volcano(
    data: AnnData | MuData | Atlas | pl.DataFrame,
    group: str | None = None,
    *,
    modality: str | None = None,
    group_by: str | None = None,
    ranking_key: str = "rank_genes_groups",
    use_adjusted_pvalue: bool = True,
    logfoldchange_threshold: float = 1.0,
    pvalue_threshold: float = 0.05,
    mapping: FeatureSpec | None = None,
    color_up: str = "#c61c71",
    color_down: str = "#2f86e8",
    color_nonsignificant: str = "#bebebe",
    size: float = 2.0,
    alpha: float = 0.8,
    threshold_lines: bool = True,
    threshold_color: str = "#3f3f3f",
    threshold_size: float = 0.4,
    threshold_linetype: str = "dashed",
    threshold_kwargs: dict | None = None,
    top_n: int | None = 10,
    label_color: str = "#1f1f1f",
    label_size: float = 4.0,
    segment_size: float = 0.4,
    label_kwargs: dict | None = None,
    nonsignificant_subsample: int | None = 2000,
    variable_column: str | None = None,
    logfoldchange_column: str | None = None,
    pvalue_column: str | None = None,
    group_column: str = "group",
    negative_log_pvalue_column: str = "negative_log_pvalue",
    significance_column: str = "significance",
    up_label: str = "up",
    down_label: str = "down",
    nonsignificant_label: str = "ns",
    rank_genes_kwargs: dict | None = None,
    min_fraction_expressed: float | None = None,
    tooltips: Literal["none"] | Sequence[str] | FeatureSpec | None = None,
    interactive: bool = False,
    **geom_kwargs,
) -> PlotSpec:
    """
    Volcano plot.

    Parameters
    ----------
    data : AnnData | MuData | Atlas | polars.DataFrame
        The single-cell data object holding a precomputed differential
        expression ranking, or a table of results with one row per gene (and
        group). The `*_column` parameters name the columns of a table.
    group : str | None, default=None
        Which level of `group_by` to plot the differential-expression
        ranking for, e.g. "B Cells" vs the rest. Required, except for a table
        of results that holds one comparison.
    modality : str | None, default=None
        Which modality's stored analysis results to use. Required for a
        multimodal object holding more than one modality, and not accepted
        otherwise.
    group_by : str | None, default=None
        Observation column to group by. When provided, the ranking is
        (re)computed if it is missing or was computed with a different
        grouping.
    ranking_key : str, default='rank_genes_groups'
        The key under which the precomputed ranking is stored on `data`.
    use_adjusted_pvalue : bool, default=True
        Whether to use adjusted p-values instead of raw p-values for the
        significance call and transform.
    logfoldchange_threshold : float, default=1.0
        Absolute log fold change threshold used to label up/down regulated.
    pvalue_threshold : float, default=0.05
        P-value threshold used to label significance.
    mapping : FeatureSpec | None, default=None
        Additional aesthetic mappings, the result of `aes()`. Merged on top of
        the default `aes(x=logfoldchange, y=negative_log_pvalue, color=significance)`.
    color_up : str, default='#c61c71'
        Color for significantly up-regulated points (cherry).
    color_down : str, default='#2f86e8'
        Color for significantly down-regulated points (blue).
    color_nonsignificant : str, default='#bebebe'
        Color for non-significant points (medium gray).
    size : float, default=2.0
        Default point size; can be overridden via `**geom_kwargs`.
    alpha : float, default=0.8
        Default point alpha; can be overridden via `**geom_kwargs`.
    threshold_lines : bool, default=True
        Whether to draw the dashed threshold lines.
    threshold_color : str, default='#3f3f3f'
        Color of the threshold lines.
    threshold_size : float, default=0.4
        Size (thickness) of the threshold lines.
    threshold_linetype : str, default='dashed'
        Line type of the threshold lines.
    threshold_kwargs : dict | None, default=None
        Additional parameters passed to the threshold `geom_hline` and
        `geom_vline` layers.
    top_n : int | None, default=10
        Number of top up- and top down-regulated genes to label, ranked by
        `-log10(pvalue)` and then by absolute log fold change. The second key
        breaks the ties among features whose p-value underflowed to zero.
        Set to `None` or `0` to disable labels.
    label_color : str, default='#1f1f1f'
        Color of the gene labels.
    label_size : float, default=4.0
        Size of the gene labels.
    segment_size : float, default=0.4
        Width of the line segment connecting the label to the point.
    label_kwargs : dict | None, default=None
        Additional parameters passed to the `geom_text` label layer.
    nonsignificant_subsample : int | None, default=2000
        Maximum number of non-significant points to keep. Significant points
        (up/down) are always kept in full. Reducing this shrinks the embedded
        data in the rendered plot (smaller HTML/notebook output) at no visible
        cost since the non-significant cloud is heavily overplotted. Set to
        `None` to keep every non-significant point. Sampling is deterministic
        (`seed=42`).
    variable_column : str | None, default=None
        Column of a table that holds the gene/feature names, 'name' by default.
        For other data, the output column name, 'variable' by default.
    logfoldchange_column : str | None, default=None
        Column of a table that holds the log2 fold changes, 'log_fold_change'
        by default. For other data, the output column name, 'logfoldchange' by
        default.
    pvalue_column : str | None, default=None
        Column of a table that holds the p-values, 'adjusted_p_value' by default
        when `use_adjusted_pvalue` is True and 'p_value' otherwise. For a column
        of raw p-values also pass `use_adjusted_pvalue=False`, which labels the
        axis. For other data, the output column name, 'pvalue_adj' or 'pvalue'
        by default.
    group_column : str, default='group'
        Column of a table that holds the groups. A table without a 'group'
        column is one comparison. Only for a table; see `group_by` for other
        data.
    negative_log_pvalue_column : str, default='negative_log_pvalue'
        Output column name for the `-log10(pvalue)` transform.
    significance_column : str, default='significance'
        Output column name for the categorical significance label.
    up_label : str, default='up'
        Label for significantly up regulated features.
    down_label : str, default='down'
        Label for significantly down regulated features.
    nonsignificant_label : str, default='ns'
        Label for non-significant features.
    rank_genes_kwargs : dict | None, default=None
        Additional keyword arguments forwarded to the ranking call when
        `group_by` triggers a (re)compute (e.g. `method='t-test'`,
        `use_raw=False`, `layer=...`, `corr_method='bonferroni'`).
    min_fraction_expressed : float | None, default=None
        Drop features detected in fewer than this fraction of `group`'s cells,
        e.g. 0.1. Features detected almost nowhere get huge, meaningless fold
        changes, so filtering them makes the plot readable. Needs detection
        rates stored with the ranking: pass `group_by` to have them recorded.
        `None` keeps every feature.
    tooltips: {'none'} | Sequence[str] | FeatureSpec | None, default=None
        Tooltips to show when hovering over the geom.
        Accepts Sequence[str] or result of `layer_tooltips()` for more complex tooltips.
        Use 'none' to disable tooltips.
    interactive : bool, default=False
        Whether to make the plot interactive.
    **geom_kwargs
        Additional parameters for the `geom_point` layer.

    Returns
    -------
    PlotSpec
        Volcano plot.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.
    UnknownParameterError
        If `key` is passed (renamed to `ranking_key`).
    KeyNotFoundError
        If the requested differential-expression result or group is missing,
        the stored ranking lacks the fold changes or p-values a volcano needs,
        or `min_fraction_expressed` is set and no detection rates are stored.
        Also if a table lacks a named column.
    InvalidArgumentError
        If `pvalue_threshold` or `min_fraction_expressed` is outside its
        accepted range, `logfoldchange_threshold`, `top_n` or
        `nonsignificant_subsample` is negative, or `min_fraction_expressed` is
        set while feature names are not unique. Also if `group` is omitted for
        anything but a table of one comparison, an argument does not apply to
        the type of `data`, two parameters name the same column of a table, or
        p-values of a table are outside [0, 1].
    InvalidArgumentTypeError
        If the fold changes or p-values of a table are not numbers.
    EmptySelectionError
        If a table has no rows or no groups.
    ValueError
        If requested tooltip columns are not present in the volcano frame.

    Notes
    -----
    Plots `-log10(pvalue)` against log fold change for the differential
    expression results of `group` (vs the rest), colored by significance and
    optionally annotated with the top up- and down-regulated genes.

    Features with a p-value of 0 have an infinite `-log10(pvalue)`. They are
    kept and drawn at `1.05 * max + 1`, where `max` is the largest finite
    `-log10(pvalue)`, so their height marks "above the axis range", not a value.

    A table of results from any test can be drawn by naming its columns. Rows
    without a finite fold change or p-value (null or NaN) are left out, since
    they have no place on the axes: DESeq2 reports no p-value for outliers, and
    no adjusted one for genes with too few counts. To draw the latter as well,
    use the raw p-values.

    When `group_by` is provided and the ranking under `ranking_key` is missing or was
    computed with different parameters, plot construction calls
    `scanpy.tl.rank_genes_groups` and writes the result to `data.uns[ranking_key]`.
    This mutates the input `AnnData`. Precompute a matching ranking and omit
    `group_by` to avoid mutation during plotting.

    An Atlas stores no ranking, so `group_by` is required and its own
    `rank_genes_groups` ranks the genes on each call; `rank_genes_kwargs` takes
    that method's arguments. Genes are named by symbol when the symbol belongs
    to one gene, else by ID.

    Examples
    --------
    A simple volcano plot.

    .. jupyter-execute::

        import scanpy as sc

        import cellestial as cl

        data = cl.datasets.bone_marrow()
        data.raw = None # prevent using raw counts

        cl.volcano(
            data,
            group="B Cells",
            group_by="cell_type_lvl1",
        )

    A table of one comparison, here with the column names of PyDESeq2.

    .. jupyter-execute::

        import polars as pl

        table = pl.DataFrame(
            {
                "gene": ["CD79A", "MS4A1", "ACTB", "LYZ"],
                "log2FoldChange": [3.1, 2.4, 0.1, -2.8],
                "padj": [1e-12, 1e-8, 0.7, 1e-10],
            }
        )

        cl.volcano(
            table,
            variable_column="gene",
            logfoldchange_column="log2FoldChange",
            pvalue_column="padj",
        )
    """
    # HANDLE: Data types
    if not isinstance(data, (AnnData, MuData, pl.DataFrame)) and not _is_atlas(data):
        raise _unsupported_results_type(data)
    _reject_renamed_ranking_key(geom_kwargs, "volcano")
    if isinstance(data, pl.DataFrame):
        _reject_table_arguments(
            modality=modality,
            group_by=group_by,
            ranking_key=None if ranking_key == "rank_genes_groups" else ranking_key,
            rank_genes_kwargs=rank_genes_kwargs,
            min_fraction_expressed=min_fraction_expressed,
        )
    else:
        if group is None:
            msg = (
                "`group` is missing, and only a table of one comparison can be drawn without it. "
                "Pass the group to compare with the rest as `group`."
            )
            raise InvalidArgumentError(msg)
        if group_column != _GROUP_COLUMN:
            msg = (
                f"`group_column={group_column!r}` names a column of a table of results, but "
                f"`data` is not a table. To rank by a column, use `group_by={group_column!r}`."
            )
            raise InvalidArgumentError(msg)
        if not _is_atlas(data):
            # Stored analysis results live inside a single modality.
            data, group_by = _modality_source(data, modality, group_by)

    # CHECK: thresholds and counts, before any ranking is computed
    if not 0 < pvalue_threshold <= 1:
        msg = (
            f"`pvalue_threshold` must be in (0, 1], got {pvalue_threshold}. "
            "Pass a significance level such as 0.05."
        )
        raise InvalidArgumentError(msg)
    if not logfoldchange_threshold >= 0:
        msg = (
            f"`logfoldchange_threshold` must be >= 0, got {logfoldchange_threshold}. "
            "It is an absolute value applied to both directions; pass e.g. 1.0."
        )
        raise InvalidArgumentError(msg)
    if top_n is not None and top_n < 0:
        msg = f"`top_n` must be >= 0 or None, got {top_n}. Use 0 or None to disable labels."
        raise InvalidArgumentError(msg)
    if nonsignificant_subsample is not None and nonsignificant_subsample < 0:
        msg = (
            f"`nonsignificant_subsample` must be >= 0 or None, got {nonsignificant_subsample}. "
            "Use None to keep every non-significant point."
        )
        raise InvalidArgumentError(msg)
    if min_fraction_expressed is not None and not 0 <= min_fraction_expressed <= 1:
        msg = (
            f"`min_fraction_expressed` must be in [0, 1] or None, got {min_fraction_expressed}. "
            "Pass a fraction of the group's cells such as 0.1."
        )
        raise InvalidArgumentError(msg)

    # NAME: the columns, which a table already has
    if isinstance(data, pl.DataFrame):
        columns = _resolve_table_columns(
            data,
            {
                "variable_column": (variable_column, "name"),
                "logfoldchange_column": (logfoldchange_column, "log_fold_change"),
                "pvalue_column": (
                    pvalue_column,
                    "adjusted_p_value" if use_adjusted_pvalue else "p_value",
                ),
            },
        )
        variable_column = columns["variable_column"]
        logfoldchange_column = columns["logfoldchange_column"]
        pvalue_column = columns["pvalue_column"]
        _check_distinct_columns(
            {
                **columns,
                "negative_log_pvalue_column": negative_log_pvalue_column,
                "significance_column": significance_column,
            }
        )
    else:
        variable_column = "variable" if variable_column is None else variable_column
        logfoldchange_column = (
            "logfoldchange" if logfoldchange_column is None else logfoldchange_column
        )
        pvalue_column = _resolve_pvalue_column(
            pvalue_column, use_adjusted_pvalue=use_adjusted_pvalue
        )

    # COMPUTE: the ranking of an Atlas, which stores none
    if _is_atlas(data):
        data = _AtlasContainer(data).ranking(
            group_by,
            modality=modality,
            ranking_key=ranking_key,
            detection_rates_of=[group] if group and min_fraction_expressed is not None else (),
            options=rank_genes_kwargs,
        )
        group_by = None

    # BUILD: dataframe via the helper
    frame = _build_volcano_frame(
        data=data,
        group=group,
        group_by=group_by,
        ranking_key=ranking_key,
        use_adjusted_pvalue=use_adjusted_pvalue,
        logfoldchange_threshold=logfoldchange_threshold,
        pvalue_threshold=pvalue_threshold,
        variable_column=variable_column,
        logfoldchange_column=logfoldchange_column,
        pvalue_column=pvalue_column,
        negative_log_pvalue_column=negative_log_pvalue_column,
        significance_column=significance_column,
        up_label=up_label,
        down_label=down_label,
        nonsignificant_label=nonsignificant_label,
        rank_genes_kwargs=rank_genes_kwargs,
        min_fraction_expressed=min_fraction_expressed,
        group_column=group_column,
    )
    # CAP: rows where -log10(pvalue) underflowed to +inf (pvalue == 0)
    # Dropping them would silently hide the most significant features (and their labels).
    # Push them just above the densest finite cluster instead.
    finite_max = cast(
        "float | None",
        frame.filter(pl.col(negative_log_pvalue_column).is_finite())[
            negative_log_pvalue_column
        ].max(),
    )
    cap = (finite_max or 0.0) * 1.05 + 1.0
    frame = frame.with_columns(
        pl.when(pl.col(negative_log_pvalue_column).is_finite())
        .then(pl.col(negative_log_pvalue_column))
        .otherwise(cap)
        .alias(negative_log_pvalue_column)
    )
    # SUBSAMPLE: cap non-significant points to keep the embedded data small.
    # The non-significant cloud overplots itself heavily, so dropping most of
    # it has no visible effect but shrinks the rendered plot's on-disk size.
    if nonsignificant_subsample is not None:
        nonsignificant = frame.filter(pl.col(significance_column) == nonsignificant_label)
        if nonsignificant.height > nonsignificant_subsample:
            significant = frame.filter(pl.col(significance_column) != nonsignificant_label)
            nonsignificant = nonsignificant.sample(n=nonsignificant_subsample, seed=42)
            frame = pl.concat([significant, nonsignificant])

    # HANDLE: tooltips
    default_tooltip_columns = [
        variable_column,
        logfoldchange_column,
        pvalue_column,
        significance_column,
    ]
    if tooltips is None:
        tooltips_spec = layer_tooltips(default_tooltip_columns)
    elif tooltips == "none" or isinstance(tooltips, str):
        tooltips_spec = tooltips
    elif isinstance(tooltips, Sequence):
        tooltip_columns = cast("list[str]", list(tooltips))
        if not set(tooltip_columns).issubset(frame.columns):
            missing = set(tooltip_columns) - set(frame.columns)
            msg = (
                f"`tooltips` names columns that are not in the volcano data: "
                f"{sorted(missing, key=str)}. Available: {frame.columns}. "
                "Pass column names from that list, or None for the default tooltips."
            )
            raise InvalidArgumentError(msg)
        tooltips_spec = layer_tooltips(tooltip_columns)
    elif isinstance(tooltips, FeatureSpec):
        tooltips_spec = tooltips

    # DEFINE: mapping with defaults
    _mapping = {
        "x": logfoldchange_column,
        "y": negative_log_pvalue_column,
        "color": significance_column,
    }
    if mapping is not None:
        _mapping.update(mapping.as_dict())

    # BUILD: volcano
    vlcn = ggplot(frame) + geom_point(
        aes(**_mapping),
        tooltips=tooltips_spec,
        size=size,
        alpha=alpha,
        **geom_kwargs,
    )

    # ADD: threshold lines
    if threshold_lines:
        _threshold_kwargs: dict[str, Any] = {
            "color": threshold_color,
            "size": threshold_size,
            "linetype": threshold_linetype,
        } | (threshold_kwargs or {})
        vlcn += geom_hline(yintercept=-np.log10(pvalue_threshold), **_threshold_kwargs)
        vlcn += geom_vline(xintercept=logfoldchange_threshold, **_threshold_kwargs)
        vlcn += geom_vline(xintercept=-logfoldchange_threshold, **_threshold_kwargs)

    # ADD: top-N gene labels
    if top_n:
        # Every feature whose p-value underflowed to zero shares the capped
        # `-log10(pvalue)`, so absolute log fold change breaks those ties
        # instead of leaving the pick to the sort's arbitrary tie order. The
        # feature name settles whatever ties remain.
        label_ranking = [
            pl.col(negative_log_pvalue_column),
            pl.col(logfoldchange_column).abs(),
            pl.col(variable_column),
        ]
        label_descending = [True, True, False]
        significant = frame.filter(pl.col(significance_column) != nonsignificant_label)
        top_up = (
            significant.filter(pl.col(significance_column) == up_label)
            .sort(label_ranking, descending=label_descending)
            .head(top_n)
        )
        top_down = (
            significant.filter(pl.col(significance_column) == down_label)
            .sort(label_ranking, descending=label_descending)
            .head(top_n)
        )
        label_frame = pl.concat([top_up, top_down])
        if label_frame.height > 0:
            _label_kwargs: dict[str, Any] = {
                "color": label_color,
                "size": label_size,
                "segment_size": segment_size,
                "point_padding": 0.3,
                "box_padding": 0.4,
                "max_overlaps": 50,
                "seed": 42,
            } | (label_kwargs or {})
            vlcn += geom_text_repel(
                data=label_frame,
                mapping=aes(
                    x=logfoldchange_column,
                    y=negative_log_pvalue_column,
                    label=variable_column,
                ),
                inherit_aes=False,
                **_label_kwargs,
            )

    # ADD: labels and theme
    vlcn += labs(
        x="logFC",
        y="-log10(Padj)" if use_adjusted_pvalue else "-log10(Pvalue)",
        color=significance_column,
    )
    vlcn += (
        scale_color_manual(
            values={
                up_label: color_up,
                down_label: color_down,
                nonsignificant_label: color_nonsignificant,
            }
        )
        + _THEME_SCATTER_BASE
    )

    # HANDLE: interactive
    if interactive:
        vlcn += ggtb(size_zoomin=-1)

    return vlcn


def volcanos(
    data: AnnData | MuData | Atlas | pl.DataFrame,
    groups: Sequence[str],
    *,
    modality: str | None = None,
    group_by: str | None = None,
    ranking_key: str = "rank_genes_groups",
    use_adjusted_pvalue: bool = True,
    logfoldchange_threshold: float = 1.0,
    pvalue_threshold: float = 0.05,
    mapping: FeatureSpec | None = None,
    color_up: str = "#c61c71",
    color_down: str = "#2f86e8",
    color_nonsignificant: str = "#bebebe",
    size: float = 2.0,
    alpha: float = 0.8,
    threshold_lines: bool = True,
    threshold_color: str = "#3f3f3f",
    threshold_size: float = 0.4,
    threshold_linetype: str = "dashed",
    threshold_kwargs: dict | None = None,
    top_n: int | None = 10,
    label_color: str = "#1f1f1f",
    label_size: float = 4.0,
    segment_size: float = 0.4,
    label_kwargs: dict | None = None,
    nonsignificant_subsample: int | None = 2000,
    variable_column: str | None = None,
    logfoldchange_column: str | None = None,
    pvalue_column: str | None = None,
    group_column: str = "group",
    negative_log_pvalue_column: str = "negative_log_pvalue",
    significance_column: str = "significance",
    up_label: str = "up",
    down_label: str = "down",
    nonsignificant_label: str = "ns",
    rank_genes_kwargs: dict | None = None,
    min_fraction_expressed: float | None = None,
    tooltips: Literal["none"] | Sequence[str] | FeatureSpec | None = None,
    interactive: bool = False,
    # multi plot args
    share_labels: bool = False,
    share_axis: bool = False,
    layers: Sequence[FeatureSpec | LayerSpec] | FeatureSpec | LayerSpec | None = None,
    # grid args
    ncol: int | None = None,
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
    Grid of volcano plots, one per group.

    Parameters
    ----------
    data : AnnData | MuData | Atlas | polars.DataFrame
        The single-cell data object holding a precomputed differential
        expression ranking, or a table of results with one row per gene (and
        group). The `*_column` parameters name the columns of a table.
    groups : Sequence[str]
        Which levels of `group_by`, or groups of a table of results, to plot,
        one subplot per group. Each shows that group's ranking, e.g. "B Cells"
        vs the rest.
    modality : str | None, default=None
        Which modality's stored analysis results to use. Required for a
        multimodal object holding more than one modality, and not accepted
        otherwise.
    group_by : str | None, default=None
        Observation column to group by. When provided, the ranking is
        (re)computed if it is missing or was computed with a different
        grouping. Computed once on the first subplot and reused thereafter.
    ranking_key : str, default='rank_genes_groups'
        The key under which the precomputed ranking is stored on `data`.
    use_adjusted_pvalue : bool, default=True
        Whether to use adjusted p-values instead of raw p-values.
    logfoldchange_threshold : float, default=1.0
        Absolute log fold change threshold used to label up/down regulated.
    pvalue_threshold : float, default=0.05
        P-value threshold used to label significance.
    mapping : FeatureSpec | None, default=None
        Additional aesthetic mappings, the result of `aes()`.
    color_up : str, default='#c61c71'
        Color for significantly up-regulated points.
    color_down : str, default='#2f86e8'
        Color for significantly down-regulated points.
    color_nonsignificant : str, default='#bebebe'
        Color for non-significant points.
    size : float, default=2.0
        Default point size; can be overridden via `**geom_kwargs`.
    alpha : float, default=0.8
        Default point alpha; can be overridden via `**geom_kwargs`.
    threshold_lines : bool, default=True
        Whether to draw the dashed threshold lines.
    threshold_color : str, default='#3f3f3f'
        Color of the threshold lines.
    threshold_size : float, default=0.4
        Size (thickness) of the threshold lines.
    threshold_linetype : str, default='dashed'
        Line type of the threshold lines.
    threshold_kwargs : dict | None, default=None
        Additional parameters passed to the threshold `geom_hline` and `geom_vline` layers.
    top_n : int | None, default=10
        Number of top up- and top down-regulated genes to label per subplot,
        ranked by `-log10(pvalue)` and then by absolute log fold change.
        Set to `None` or `0` to disable labels.
    label_color : str, default='#1f1f1f'
        Color of the gene labels.
    label_size : float, default=4.0
        Size of the gene labels.
    segment_size : float, default=0.4
        Width of the line segment connecting the label to the point.
    label_kwargs : dict | None, default=None
        Additional parameters passed to the `geom_text_repel` label layer.
    nonsignificant_subsample : int | None, default=2000
        Maximum number of non-significant points to keep per subplot. Significant
        points (up/down) are always kept in full. Reducing this shrinks the
        embedded data in the rendered grid (smaller HTML/notebook output) at no
        visible cost since the non-significant cloud is heavily overplotted. Set
        to `None` to keep every non-significant point. Sampling is deterministic
        (`seed=42`).
    variable_column : str | None, default=None
        Column of a table that holds the gene/feature names, 'name' by default.
        For other data, the output column name, 'variable' by default.
    logfoldchange_column : str | None, default=None
        Column of a table that holds the log2 fold changes, 'log_fold_change'
        by default. For other data, the output column name, 'logfoldchange' by
        default.
    pvalue_column : str | None, default=None
        Column of a table that holds the p-values, 'adjusted_p_value' by default
        when `use_adjusted_pvalue` is True and 'p_value' otherwise. For a column
        of raw p-values also pass `use_adjusted_pvalue=False`, which labels the
        axis. For other data, the output column name, 'pvalue_adj' or 'pvalue'
        by default.
    group_column : str, default='group'
        Column of a table that holds the groups. A table without a 'group'
        column is one comparison. Only for a table; see `group_by` for other
        data.
    negative_log_pvalue_column : str, default='negative_log_pvalue'
        Output column name for the `-log10(pvalue)` transform.
    significance_column : str, default='significance'
        Output column name for the categorical significance label.
    up_label : str, default='up'
        Label for significantly up regulated features.
    down_label : str, default='down'
        Label for significantly down regulated features.
    nonsignificant_label : str, default='ns'
        Label for non-significant features.
    rank_genes_kwargs : dict | None, default=None
        Additional keyword arguments forwarded to the ranking call when
        `group_by` triggers a (re)compute.
    min_fraction_expressed : float | None, default=None
        Drop features detected in fewer than this fraction of each panel's
        group, e.g. 0.1. See :func:`volcano`. `None` keeps every feature.
    tooltips: {'none'} | Sequence[str] | FeatureSpec | None, default=None
        Tooltips to show when hovering over the geom.
    interactive : bool, default=False
        Whether to make the plot interactive.
    share_labels : bool, default=False
        Whether to collect identical axis titles into one per run of plots along a
        row or column.
    share_axis : bool, default=False
        Whether to keep one axis per run of neighbouring plots whose axes are
        identical (same range, or shared through `sharex` / `sharey`).
    layers : Sequence[FeatureSpec|LayerSpec] | FeatureSpec | LayerSpec | None, default=None
        Layers to add to all the plots in the grid.
    ncol : int, default=None
        Number of columns in grid. If not specified, shows plots horizontally, in one row.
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
        Additional parameters for the `geom_point` layer of each subplot.

    Returns
    -------
    SupPlotsSpec
        Grid of volcano plots.

    Raises
    ------
    UnknownParameterError
        If `key` is passed (renamed to `ranking_key`).
    EmptySelectionError
        If `groups` is empty.
    InvalidArgumentError
        If `ncol` is below 1, or a threshold is outside its accepted range
        (see :func:`volcano`).

    Notes
    -----
    Builds a volcano plot for each entry in `groups` (vs the rest) and
    arranges them in a grid via `gggrid`. All single-plot styling and
    threshold options behave the same as in :func:`volcano`, and so do tables of
    results, which need a column of groups here.

    When `group_by` is provided and the ranking under `ranking_key` is missing or was
    computed with different parameters, plot construction calls
    `scanpy.tl.rank_genes_groups` and writes the result to `data.uns[ranking_key]`.
    This mutates the input `AnnData`. Precompute a matching ranking and omit
    `group_by` to avoid mutation during plotting.

    An Atlas stores no ranking, so `group_by` is required and its own
    `rank_genes_groups` ranks the genes on each call; `rank_genes_kwargs` takes
    that method's arguments. Genes are named by symbol when the symbol belongs
    to one gene, else by ID.

    Examples
    --------
    .. jupyter-execute::

        import scanpy as sc

        import cellestial as cl

        data = cl.datasets.bone_marrow()
        data.raw = None # prevent using raw counts

        cl.volcanos(
            data,
            groups=["B Cells", "Monocytes", "Erythroid", "Lymphocytes"],
            group_by="cell_type_lvl1",
            ncol=2,
        )
    """
    _reject_renamed_ranking_key(geom_kwargs, "volcanos")
    if not isinstance(groups, Sequence) or isinstance(groups, str):
        msg = _plural_type_message(groups, "groups", "volcano")
        raise InvalidArgumentTypeError(msg)
    if len(groups) == 0:
        msg = "`groups` is empty, so there is nothing to plot. Pass at least one group."
        raise EmptySelectionError(msg)
    if ncol is not None and ncol < 1:
        msg = f"`ncol` must be >= 1 or None, got {ncol}. Pass None to put every panel in one row."
        raise InvalidArgumentError(msg)

    # COMPUTE: the ranking of an Atlas once for all panels
    if _is_atlas(data):
        data = _AtlasContainer(data).ranking(
            group_by,
            modality=modality,
            ranking_key=ranking_key,
            detection_rates_of=groups if min_fraction_expressed is not None else (),
            options=rank_genes_kwargs,
        )
        group_by = modality = None

    plots = []
    for i, group in enumerate(groups):
        plot = volcano(
            data=data,
            group=group,
            modality=modality,
            # Only the first panel may (re)compute the ranking: arguments the stored
            # parameters do not record (e.g. `pts`) would otherwise look stale on
            # every panel and recompute it each time.
            group_by=group_by if i == 0 else None,
            ranking_key=ranking_key,
            use_adjusted_pvalue=use_adjusted_pvalue,
            logfoldchange_threshold=logfoldchange_threshold,
            pvalue_threshold=pvalue_threshold,
            mapping=mapping,
            color_up=color_up,
            color_down=color_down,
            color_nonsignificant=color_nonsignificant,
            size=size,
            alpha=alpha,
            threshold_lines=threshold_lines,
            threshold_color=threshold_color,
            threshold_size=threshold_size,
            threshold_linetype=threshold_linetype,
            threshold_kwargs=threshold_kwargs,
            top_n=top_n,
            label_color=label_color,
            label_size=label_size,
            segment_size=segment_size,
            label_kwargs=label_kwargs,
            nonsignificant_subsample=nonsignificant_subsample,
            variable_column=variable_column,
            logfoldchange_column=logfoldchange_column,
            pvalue_column=pvalue_column,
            group_column=group_column,
            negative_log_pvalue_column=negative_log_pvalue_column,
            significance_column=significance_column,
            up_label=up_label,
            down_label=down_label,
            nonsignificant_label=nonsignificant_label,
            rank_genes_kwargs=rank_genes_kwargs,
            min_fraction_expressed=min_fraction_expressed,
            tooltips=tooltips,
            **geom_kwargs,
        )

        # handle the layers
        if layers is not None:
            if isinstance(layers, (FeatureSpec, LayerSpec)):
                layers = [layers]
            for layer in layers:
                plot += layer

        plots.append(plot)

    vlcns = gggrid(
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

    if interactive:
        vlcns += ggtb(size_zoomin=-1)

    return vlcns
