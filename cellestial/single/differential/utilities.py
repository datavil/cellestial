from __future__ import annotations

__lazy_modules__ = ["anndata", "mudata", "numpy"]

from difflib import get_close_matches
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from anndata import AnnData
from mudata import MuData

from cellestial.util.errors import (
    EmptySelectionError,
    InvalidArgumentError,
    InvalidArgumentTypeError,
    KeyNotFoundError,
    UnknownParameterError,
    UnsupportedDataTypeError,
    _ranking_not_found_message,
    _unsupported_data_type,
)
from cellestial.util.utilities import _warn

if TYPE_CHECKING:
    from collections.abc import Sequence

    from polars import DataFrame


def _reject_renamed_ranking_key(geom_kwargs: dict[str, object], function_name: str) -> None:
    """Raise if `key` was passed, which `**geom_kwargs` would otherwise swallow silently."""
    if "key" in geom_kwargs:
        msg = (
            f"`key` is not a parameter of `{function_name}`; to choose a stored ranking "
            f"use `ranking_key={geom_kwargs['key']!r}`."
        )
        raise UnknownParameterError(msg)


def _close_match_hint(value: object, options: Sequence[object]) -> str:
    """Return `"; did you mean 'x'?"` for the closest option (ignoring case), else `"."`."""
    by_lowercase = {str(option).lower(): str(option) for option in options}
    matches = get_close_matches(str(value).lower(), list(by_lowercase), n=1)
    return f"; did you mean {by_lowercase[matches[0]]!r}?" if matches else "."


def _resolve_pvalue_column(pvalue_column: str | None, *, use_adjusted_pvalue: bool) -> str:
    """Name the p-value column after the values it actually holds."""
    if pvalue_column is not None:
        return pvalue_column
    return "pvalue_adj" if use_adjusted_pvalue else "pvalue"


# The column of groups when `group_column` is left at its default.
_GROUP_COLUMN = "group"


def _unsupported_results_type(received: object) -> UnsupportedDataTypeError:
    """Build the error for data that is no ranking, saying how to turn other tables into one."""
    error = _unsupported_data_type(received, AnnData, MuData, "Atlas", "polars DataFrame")
    module = type(received).__module__.partition(".")[0]
    if isinstance(received, pl.LazyFrame):
        return UnsupportedDataTypeError(f"{error} Call `.collect()` on it first.")
    if module == "pandas":
        return UnsupportedDataTypeError(
            f"{error} Convert it with `polars.from_pandas(table.reset_index())`, "
            "which keeps the gene names of the index as a column."
        )
    return error


def _reject_table_arguments(**arguments: object) -> None:
    """Raise when an argument that chooses or computes a ranking comes with a table of results."""
    given = [name for name, value in arguments.items() if value is not None]
    if given:
        names = ", ".join(f"`{name}`" for name in given)
        hint = (
            " Name the table's column of groups as `group_column`." if "group_by" in given else ""
        )
        msg = (
            f"{names} cannot be used with a table of results, which is already computed. "
            f"Leave out {names}.{hint}"
        )
        raise InvalidArgumentError(msg)


def _resolve_table_columns(
    table: DataFrame, columns: dict[str, tuple[str | None, str]]
) -> dict[str, str]:
    """
    Return the column of a table of results that each parameter names.

    Parameters
    ----------
    table : DataFrame
        The table of results.
    columns : dict[str, tuple[str | None, str]]
        The value of each parameter and the column it defaults to.

    Returns
    -------
    dict[str, str]
        The column of each parameter.

    Raises
    ------
    EmptySelectionError
        If the table has no rows.
    KeyNotFoundError
        If a column is not in the table. All missing ones are named at once.
    """
    if table.is_empty():
        msg = "The table of results has no rows, so there is nothing to plot. Check its filters."
        raise EmptySelectionError(msg)
    resolved = {
        parameter: default if given is None else given
        for parameter, (given, default) in columns.items()
    }
    missing = {
        parameter: column for parameter, column in resolved.items() if column not in table.columns
    }
    if missing:
        described = ", ".join(f"{column!r} (`{name}`)" for name, column in missing.items())
        # Only a name the caller typed can be a typo.
        hints = [
            f"For {column!r}{_close_match_hint(column, table.columns)}"
            for name, column in missing.items()
            if columns[name][0] is not None and _close_match_hint(column, table.columns) != "."
        ]
        msg = (
            f"The table has no column {described}. {' '.join([*hints, ''])}"
            f"Available columns: {table.columns}. Name the right columns with "
            f"{', '.join(f'`{name}`' for name in missing)}."
        )
        raise KeyNotFoundError(msg)
    return resolved


def _check_distinct_columns(columns: dict[str, str]) -> None:
    """Raise when two parameters name the same column, as one would overwrite the other."""
    parameters: dict[str, list[str]] = {}
    for parameter, column in columns.items():
        parameters.setdefault(column, []).append(f"`{parameter}`")
    for column, names in parameters.items():
        if len(names) > 1:
            msg = (
                f"The column {column!r} is named by {' and '.join(names)}, but each needs its "
                "own. Pass another name for one of them, or rename the column of the table."
            )
            raise InvalidArgumentError(msg)


def _table_groups(table: DataFrame, group_column: str, variable_column: str) -> list[str] | None:
    """
    List the groups of a table of results in order of appearance.

    Notes
    -----
    Returns `None` for a table without a column of groups, which holds one
    comparison. Only the default `group_column` may be absent.
    """
    if group_column not in table.columns:
        if group_column != _GROUP_COLUMN:
            msg = (
                f"The table has no column {group_column!r} (`group_column`)"
                f"{_close_match_hint(group_column, table.columns)} "
                f"Available columns: {table.columns}. Name the column of groups as "
                "`group_column`, or leave it out for a table of one comparison."
            )
            raise KeyNotFoundError(msg)
        if table[variable_column].drop_nulls().is_duplicated().any():
            _warn(
                f"The table has no column {group_column!r}, so it is drawn as one comparison, "
                f"but names in {variable_column!r} repeat. If it holds several comparisons, "
                "name the column that tells them apart as `group_column`."
            )
        return None
    groups = table[group_column].drop_nulls().cast(pl.String).unique(maintain_order=True).to_list()
    if not groups:
        msg = (
            f"The column {group_column!r} (`group_column`) of the table holds only nulls, so "
            "there is no group to plot. Fill in the groups, or drop the column if the table "
            "holds one comparison."
        )
        raise EmptySelectionError(msg)
    return groups


def _check_table_groups(
    requested: Sequence[str], available: list[str] | None, *, parameter: str, group_column: str
) -> None:
    """Raise when a requested group is not in a table of results."""
    if available is None:
        msg = (
            f"`{parameter}` was passed, but the table has no column {group_column!r} to find it "
            f"in. Name the column of groups as `group_column`, or leave out `{parameter}` for a "
            "table of one comparison."
        )
        raise InvalidArgumentError(msg)
    unknown = [group for group in requested if group not in available]
    if unknown:
        hint = _close_match_hint(unknown[0], available)
        msg = (
            f"Groups {unknown!r} not found in the column {group_column!r} of the table{hint} "
            f"Available groups: {available}. Pass `{parameter}` from that list."
        )
        raise KeyNotFoundError(msg)


def _table_numbers(table: DataFrame, column: str, parameter: str) -> pl.Expr:
    """Select a column of numbers from a table of results, or raise if it holds something else."""
    dtype = table.schema[column]
    # A column of nulls alone has no type of its own.
    if not dtype.is_numeric() and dtype != pl.Null:
        msg = (
            f"The column {column!r} (`{parameter}`) of the table must hold numbers, but holds "
            f"{dtype}. Name another column as `{parameter}`, or convert it. If a CSV file marks "
            "missing values as NA, read it with `polars.read_csv(path, null_values='NA')`."
        )
        raise InvalidArgumentTypeError(msg)
    return pl.col(column).cast(pl.Float64)


def _select_table_group(table: DataFrame, group: str | None, group_column: str) -> DataFrame:
    """Return the rows of one group of a table of results, or every row when `group` is None."""
    if group is None:
        return table
    return table.filter(pl.col(group_column).cast(pl.String) == group)


def _build_volcano_frame(
    data: AnnData | DataFrame,
    group: str | None,
    *,
    group_by: str | None = None,
    ranking_key: str = "rank_genes_groups",
    use_adjusted_pvalue: bool = True,
    logfoldchange_threshold: float = 1.0,
    pvalue_threshold: float = 0.05,
    variable_column: str = "variable",
    logfoldchange_column: str = "logfoldchange",
    pvalue_column: str | None = None,
    negative_log_pvalue_column: str = "negative_log_pvalue",
    significance_column: str = "significance",
    up_label: str = "up",
    down_label: str = "down",
    nonsignificant_label: str = "ns",
    rank_genes_kwargs: dict | None = None,
    min_fraction_expressed: float | None = None,
    group_column: str = _GROUP_COLUMN,
) -> DataFrame:
    """
    Build a volcano-plot-ready frame.

    Parameters
    ----------
    data : AnnData | DataFrame
        The single-cell data object holding a precomputed differential
        expression ranking, or a table of results. The columns of a table are
        read by the names the output has.
    group : str | None
        The group name to extract results for. `None` is accepted for a table
        of one comparison.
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
    variable_column : str, default='variable'
        Output column name for the gene/feature names.
    logfoldchange_column : str, default='logfoldchange'
        Output column name for the log fold changes.
    pvalue_column : str | None, default=None
        Output column name for the p-values. Defaults to `pvalue_adj` when
        `use_adjusted_pvalue` is True and `pvalue` otherwise.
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
        Drop features detected in fewer than this fraction of `group`'s cells.
        Reads the detection rates stored with the ranking; when `group_by`
        triggers a (re)compute, they are recorded. `None` keeps every feature.
    group_column : str, default='group'
        The column of a table that holds the groups.

    Returns
    -------
    DataFrame
        A polars DataFrame with one row per feature and the columns named
        according to the `*_column` parameters above.

    Raises
    ------
    KeyNotFoundError
        If `group_by`, the ranking, `group`, the fields a volcano needs, or the detection
        rates `min_fraction_expressed` needs are missing.
    InvalidArgumentError
        If `min_fraction_expressed` is set and feature names are not unique, `group` is
        omitted for a table of several groups, or p-values of a table are outside [0, 1].
    InvalidArgumentTypeError
        If the fold changes or p-values of a table are not numbers.

    Notes
    -----
    Extracts the ranking for `group` and adds derived columns
    `-log10(pvalue)` and a categorical significance label (up / down / ns)
    based on the supplied thresholds.
    """
    pvalue_column = _resolve_pvalue_column(pvalue_column, use_adjusted_pvalue=use_adjusted_pvalue)

    # HANDLE: Data types
    if isinstance(data, AnnData):
        # COMPUTE: rank_genes_groups if requested and missing/stale
        if group_by is not None:
            existing_params = data.uns.get(ranking_key, {}).get("params", {})
            desired_params = {"groupby": group_by, **(rank_genes_kwargs or {})}
            stale = any(existing_params.get(k) != v for k, v in desired_params.items())
            # The stored parameters do not record `pts`, so check the result itself.
            lacks_detection_rates = (
                min_fraction_expressed is not None and "pts" not in data.uns.get(ranking_key, {})
            )
            if ranking_key not in data.uns or stale or lacks_detection_rates:
                if group_by not in data.obs.columns:
                    columns = list(data.obs.columns)
                    hint = _close_match_hint(group_by, columns)
                    msg = (
                        f"`group_by={group_by!r}` is not an observation column{hint} "
                        f"Available columns: {columns}."
                    )
                    raise KeyNotFoundError(msg)
                import scanpy as sc

                ranking_kwargs = dict(rank_genes_kwargs or {})
                if min_fraction_expressed is not None:
                    ranking_kwargs["pts"] = True
                # scanpy clears the stored ranking before computing, so put it back on failure.
                stored = data.uns.get(ranking_key)
                try:
                    sc.tl.rank_genes_groups(
                        data,
                        groupby=group_by,
                        key_added=ranking_key,
                        **ranking_kwargs,
                    )
                except BaseException:
                    data.uns.pop(ranking_key, None)
                    if stored is not None:
                        data.uns[ranking_key] = stored
                    raise
        # CHECK: differential expression results exist
        if ranking_key not in data.uns:
            hint = _close_match_hint(ranking_key, list(data.uns))
            msg = (
                f"No stored ranking named {ranking_key!r}{hint} Pass `group_by` to compute "
                "one, or pass the name of a stored ranking as `ranking_key`."
            )
            raise KeyNotFoundError(msg)
        results = data.uns[ranking_key]
        # CHECK: group exists in the results
        available_groups = list(results["names"].dtype.names)
        if group not in available_groups:
            hint = _close_match_hint(group, available_groups)
            msg = (
                f"Group `{group}` not found{hint} Available groups: {available_groups}. "
                "Pass one of them as `group`."
            )
            raise KeyNotFoundError(msg)
        # CHECK: detection rates exist when the filter needs them
        if min_fraction_expressed is not None and "pts" not in results:
            msg = (
                f"`min_fraction_expressed` needs detection rates, but the ranking under "
                f"`{ranking_key}` was computed without them. Pass `group_by` to recompute it with "
                "them recorded, or rank with `pts=True`."
            )
            raise KeyNotFoundError(msg)
        # SELECT: which p-value field to pull
        pvalue_field = "pvals_adj" if use_adjusted_pvalue else "pvals"
        # CHECK: the ranking carries what a volcano needs (logistic regression does not)
        missing_fields = [
            field for field in ("logfoldchanges", pvalue_field) if field not in results
        ]
        if missing_fields:
            msg = (
                f"The ranking `{ranking_key}` has no {missing_fields} to draw a volcano from. "
                "Rank with a test that reports fold changes and p-values "
                "(e.g. method='wilcoxon' or 't-test')."
            )
            raise KeyNotFoundError(msg)
        # EXTRACT: per-group columns from the recarrays
        frame = pl.DataFrame(
            {
                variable_column: list(results["names"][group]),
                logfoldchange_column: np.asarray(
                    results["logfoldchanges"][group], dtype=np.float64
                ),
                pvalue_column: np.asarray(results[pvalue_field][group], dtype=np.float64),
            }
        )
        # FILTER: features detected in too few of the group's cells
        if min_fraction_expressed is not None:
            detection_rates = results["pts"][group]
            if not detection_rates.index.is_unique:
                duplicated = sorted(set(detection_rates.index[detection_rates.index.duplicated()]))
                msg = (
                    "`min_fraction_expressed` matches detection rates to features by name, "
                    f"but feature names are not unique: {duplicated[:5]}. Make the feature "
                    "names unique (then rerank), or pass `min_fraction_expressed=None`."
                )
                raise InvalidArgumentError(msg)
            detection_rates = detection_rates.reindex(frame[variable_column].to_list())
            frame = frame.filter(pl.Series(detection_rates.to_numpy() >= min_fraction_expressed))
    elif isinstance(data, pl.DataFrame):
        available = _table_groups(data, group_column, variable_column)
        if group is not None:
            _check_table_groups([group], available, parameter="group", group_column=group_column)
        elif available is not None:
            if len(available) > 1:
                msg = (
                    f"The table holds {len(available)} groups in its column {group_column!r}, "
                    f"but a volcano plot shows one. Pass one of them as `group`: {available}."
                )
                raise InvalidArgumentError(msg)
            group = available[0]
        frame = _select_table_group(data, group, group_column).select(
            pl.col(variable_column).cast(pl.String),
            _table_numbers(data, logfoldchange_column, "logfoldchange_column"),
            _table_numbers(data, pvalue_column, "pvalue_column"),
        )
        # A column of scores or of -log10 p-values would draw a wrong plot without a word.
        pvalues = frame[pvalue_column].drop_nulls()
        pvalues = pvalues.filter(pvalues.is_finite())
        if not pvalues.is_between(0, 1).all():
            msg = (
                f"The column {pvalue_column!r} (`pvalue_column`) of the table must hold p-values "
                f"between 0 and 1, but ranges from {pvalues.min()} to {pvalues.max()}. "
                "Name the column of untransformed p-values as `pvalue_column`."
            )
            raise InvalidArgumentError(msg)
    else:
        raise _unsupported_results_type(data)

    frame = frame.filter(
        pl.col(logfoldchange_column).is_not_null()
        & pl.col(logfoldchange_column).is_finite()
        & pl.col(pvalue_column).is_not_null()
        & pl.col(pvalue_column).is_finite()
    )

    # CRITICAL PARTS: Dataframe Operations
    # 1. -log10(pvalue) transform
    frame = frame.with_columns(
        pl.col(pvalue_column).log10().neg().alias(negative_log_pvalue_column),
    )
    # 2. Significance label based on log fold change and p-value thresholds
    frame = frame.with_columns(
        pl.when(
            (pl.col(pvalue_column) < pvalue_threshold)
            & (pl.col(logfoldchange_column) >= logfoldchange_threshold)
        )
        .then(pl.lit(up_label))
        .when(
            (pl.col(pvalue_column) < pvalue_threshold)
            & (pl.col(logfoldchange_column) <= -logfoldchange_threshold)
        )
        .then(pl.lit(down_label))
        .otherwise(pl.lit(nonsignificant_label))
        .cast(pl.Categorical)
        .alias(significance_column),
    )
    # 3. Round float columns to keep the embedded JSON compact when the frame
    #    is serialized into the plot output (significant on-disk size win).
    frame = frame.with_columns(
        pl.col(logfoldchange_column).round(4),
        pl.col(negative_log_pvalue_column).round(4),
    )

    return frame


def _build_markers_frame(
    data: AnnData | DataFrame,
    *,
    ranking_key: str,
    n_genes: int,
    groups: Sequence[str] | None,
    variable_column: str,
    score_column: str,
    rank_column: str,
    group_column: str,
) -> tuple[DataFrame, Sequence[str | None], str | None]:
    """
    Build a long-form frame of the top-N ranked genes and scores per group.

    Parameters
    ----------
    data : AnnData | DataFrame
        Source object that already holds a precomputed ranking result, or a
        table of results. The columns of a table are read by the names the
        output has.
    ranking_key : str
        The key under which the precomputed ranking is stored on `data`.
    n_genes : int
        Number of top genes to pull per group.
    groups : Sequence[str] | None
        Subset of groups to include, in order. `None` keeps all groups in
        their stored order.
    variable_column : str
        Output column name for the gene/feature names.
    score_column : str
        Output column name for the ranking scores.
    rank_column : str
        Output column name for the per-group rank index (0-based).
    group_column : str
        Output column name for the group label.

    Returns
    -------
    frame : DataFrame
        Long-form polars DataFrame with one row per (group, gene).
    selected : Sequence[str | None]
        The selected group labels, in plotting order. `[None]` for a table of
        one comparison, which names no group.
    group_by : str | None
        The categorical key used when the ranking was computed. `None` for a
        table, which does not record it.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.
    KeyNotFoundError
        If the ranking result, a requested group, or the stored grouping
        is missing.
    EmptySelectionError
        If `groups` is an empty sequence.
    ValueError
        If `n_genes` is out of range.

    Notes
    -----
    Pulls the top `n_genes` gene names and their scores for each selected
    group from a precomputed ranking. Unlike the heatmap extractor, genes
    are kept per group with no cross-group de-duplication, since each group
    is drawn in its own panel.

    The genes of a table are ranked by score here, since a table can come in
    any order, and a group with fewer than `n_genes` genes shows them all.
    """
    if n_genes < 1:
        msg = f"`n_genes` must be >= 1, got {n_genes}. Pass a positive integer."
        raise InvalidArgumentError(msg)

    if isinstance(data, AnnData):
        if ranking_key not in data.uns:
            msg = _ranking_not_found_message(ranking_key, list(data.uns))
            raise KeyNotFoundError(msg)

        record = data.uns[ranking_key]
        if "names" not in record or "scores" not in record or "params" not in record:
            msg = (
                f"The stored entry `{ranking_key}` is not a differential expression ranking "
                "(it has no gene names, scores, or parameters). Pass the name of a stored "
                "ranking as `ranking_key`, or compute a ranking first."
            )
            raise KeyNotFoundError(msg)

        names = record["names"]
        scores = record["scores"]
        available_groups = list(names.dtype.names)

        if groups is None:
            selected = available_groups
        else:
            selected = list(groups)
            if not selected:
                msg = (
                    "`groups` is empty, so there is nothing to plot. "
                    f"Pass None for all groups or pick from {available_groups!r}."
                )
                raise EmptySelectionError(msg)
            unknown = [group for group in selected if group not in available_groups]
            if unknown:
                msg = (
                    f"Groups {unknown!r} not found in the ranking `{ranking_key}`. "
                    f"Available: {available_groups!r}. Pass groups from that list."
                )
                raise KeyNotFoundError(msg)

        n_available = len(names)
        if n_genes > n_available:
            msg = (
                f"`n_genes={n_genes}` exceeds the {n_available} genes in the ranking "
                f"`{ranking_key}`. Pass `n_genes` <= {n_available}."
            )
            raise InvalidArgumentError(msg)

        # Non-finite scores are dropped before taking the top `n_genes`, so every
        # panel keeps `n_genes` genes (when that many are finite) with gapless ranks.
        group_frames = []
        for group in selected:
            group_frame = (
                pl.DataFrame(
                    {
                        variable_column: [str(name) for name in names[group]],
                        score_column: np.asarray(scores[group], dtype=np.float64),
                    }
                )
                .filter(pl.col(score_column).is_finite())
                .head(n_genes)
            )
            group_frames.append(
                group_frame.select(
                    pl.lit(group).alias(group_column),
                    pl.int_range(pl.len(), dtype=pl.Int64).alias(rank_column),
                    variable_column,
                    score_column,
                )
            )
        frame = pl.concat(group_frames)

        params = record["params"]
        stored_group_by = params.get("groupby")
        if stored_group_by is None:
            msg = (
                f"The ranking `{ranking_key}` does not record the column it grouped by, "
                "so `group_by` cannot be inferred. Recompute the ranking for a grouping column."
            )
            raise KeyNotFoundError(msg)

        # Round scores to keep the embedded JSON compact when the frame is
        # serialized into the plot output.
        frame = frame.with_columns(pl.col(score_column).round(4))

        return frame, list(selected), str(stored_group_by)

    if isinstance(data, pl.DataFrame):
        available = _table_groups(data, group_column, variable_column)
        if groups is not None:
            if not groups:
                msg = (
                    "`groups` is empty, so there is nothing to plot. "
                    f"Pass None for all groups or pick from {available!r}."
                )
                raise EmptySelectionError(msg)
            _check_table_groups(groups, available, parameter="groups", group_column=group_column)
        panels = list(groups) if groups is not None else available or [None]
        score = _table_numbers(data, score_column, "score_column")
        frame = pl.concat(
            _select_table_group(data, group, group_column)
            .select(pl.col(variable_column).cast(pl.String), score)
            .filter(pl.col(score_column).is_finite())
            .sort(score_column, descending=True, maintain_order=True)
            .head(n_genes)
            .select(
                pl.lit(group, dtype=pl.String).alias(group_column),
                pl.int_range(pl.len(), dtype=pl.Int64).alias(rank_column),
                variable_column,
                pl.col(score_column).round(4),
            )
            for group in panels
        )
        return frame, panels, None

    raise _unsupported_results_type(data)
