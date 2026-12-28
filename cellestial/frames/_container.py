from __future__ import annotations

__lazy_modules__ = ["anndata", "mudata", "numpy", "pandas", "scipy.sparse"]

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import polars as pl
from anndata import AnnData
from mudata import MuData
from scipy.sparse import issparse

from cellestial.util.errors import (
    AmbiguousColumnError,
    AmbiguousVariableError,
    InvalidArgumentError,
    KeyNotFoundError,
    VariableNotFoundError,
    _did_you_mean,
    _unsupported_data_type,
)
from cellestial.util.utilities import _is_atlas

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from cytoplex import Atlas
    from numpy.typing import NDArray


def _as_array(embedding):
    """
    Return an embedding as something positionally indexable by column.

    Notes
    -----
    An embedding store accepts a `DataFrame` as well as an array, and callers
    index embeddings as `value[:, column]`, which a `DataFrame` reads as a label
    lookup and rejects.
    """
    if isinstance(embedding, pd.DataFrame):
        return embedding.to_numpy()
    return embedding


class _Container:
    """
    Backend-agnostic view over a single-cell data object.

    Notes
    -----
    Internal, never appears in a public signature and is not exported. Build one
    with `_container`.

    Answers the questions cellestial asks of a data object (metadata tables,
    identifiers, embeddings, variable columns) so that no other module needs to
    know which backend it received. This base implementation is written against
    the attributes AnnData and MuData share, so it is correct for both;
    `_MuDataContainer` overrides only the methods that diverge.
    """

    __slots__ = ("_data",)

    # Annotation only, no assignment, so it coexists with `__slots__`.
    _data: AnnData | MuData

    def __init__(self, data: AnnData | MuData) -> None:
        self._data = data

    # -----------------------------------------------------------------------
    # shared by AnnData and MuData
    # -----------------------------------------------------------------------

    def observation_metadata(self) -> pd.DataFrame:
        """Return the observation metadata table."""
        part = self._data.obs
        if not isinstance(part, pd.DataFrame):  # in case of Dataset2D
            part = part.to_memory()
        return part

    def variable_metadata(self) -> pd.DataFrame:
        """Return the variable metadata table."""
        part = self._data.var
        if not isinstance(part, pd.DataFrame):  # in case of Dataset2D
            part = part.to_memory()
        return part

    def observation_columns(self) -> pd.Index:
        """
        Return the observation metadata column names.

        Notes
        -----
        Separate from `observation_metadata` so that callers which only ask
        whether a name exists never pull a backed table into memory.
        """
        return self._data.obs.columns

    def variable_columns(self) -> pd.Index:
        """Return the variable metadata column names."""
        return self._data.var.columns

    def observation_names(self) -> pd.Index:
        """Return the observation identifiers."""
        return self._data.obs_names

    def variable_names(self) -> pd.Index:
        """Return the variable identifiers."""
        return self._data.var_names

    def n_observations(self) -> int:
        """Return the number of observations."""
        return self._data.n_obs

    # -----------------------------------------------------------------------
    # overridden by `_MuDataContainer`
    # -----------------------------------------------------------------------

    def modality_names(self) -> list[str]:
        """Return the modality names, empty when the object has no modalities."""
        return []

    def select_modality(self, modality: str | None) -> AnnData:
        """
        Return the data object supplying stored analysis results.

        Raises
        ------
        KeyNotFoundError
            If a modality is requested but the data object has none.
        """
        if modality is not None:
            msg = (
                f"`modality={modality!r}` was given but this data object has no modalities. "
                "Drop the argument."
            )
            raise KeyNotFoundError(msg)
        # `_container` only builds this class for an AnnData; a multimodal
        # object always gets `_MuDataContainer`.
        return cast("AnnData", self._data)

    def modality_column(self, modality: str | None, column: str) -> str:
        """Return `column` as the selected modality names it."""
        return column

    def container_column(self, modality: str | None, column: str) -> str:
        """Return the container's name for a column of the selected modality."""
        return column

    def observation_embeddings(self) -> dict[str, NDArray]:
        """Return the observation-axis embeddings."""
        return {name: _as_array(value) for name, value in self._data.obsm.items()}

    def observation_embedding_widths(self) -> dict[str, int]:
        """Return the number of dimensions of each observation-axis embedding."""
        return {name: value.shape[1] for name, value in self.observation_embeddings().items()}

    def variable_embeddings(self) -> dict[str, NDArray]:
        """Return the variable-axis embeddings."""
        return {name: _as_array(value) for name, value in self._data.varm.items()}

    def owns_variable(self, key: str) -> bool:
        """
        Check whether `key` names a variable.

        Notes
        -----
        Unlike `resolve_variable`, this never raises on an unknown key.
        """
        return key in self._data.var_names

    def resolve_variable(self, key: str) -> tuple[str | None, str]:
        """
        Resolve `key` to the modality owning it and its name within that modality.

        Raises
        ------
        VariableNotFoundError
            If `key` does not name a variable.
        """
        if key not in self._data.var_names:
            msg = f"Keys not found in variable names: [{key!r}]"
            hint = _did_you_mean(key, self._data.var_names)
            if hint:
                msg += f". {hint}"
            raise VariableNotFoundError(msg)
        return None, key

    @staticmethod
    def _require_matrix(part: AnnData | MuData, keys: Sequence[str], where: str) -> None:
        """
        Reject reading variables from an object that has no main expression matrix.

        Raises
        ------
        KeyNotFoundError
            If the main matrix is absent (values only stored elsewhere).
        """
        if keys and part.X is None:
            msg = (
                f"Cannot read variables {list(keys)!r}: {where} has no main expression "
                "matrix. Store the values to plot as the main matrix (e.g. copy a layer "
                "into it) and try again."
            )
            raise KeyNotFoundError(msg)

    @staticmethod
    def _require_unique_variables(names: pd.Index, keys: Sequence[str], where: str) -> None:
        """
        Reject keys that name more than one variable.

        Raises
        ------
        AmbiguousVariableError
            If any key matches more than one variable.

        Notes
        -----
        A name matching several columns has no single set of values, and
        slicing on it silently yields the wrong ones rather than failing.
        """
        if names.is_unique:  # cached by pandas, so the common path is free
            return
        counts = names.value_counts()
        repeated = [key for key in dict.fromkeys(keys) if counts.get(key, 0) > 1]
        if repeated:
            msg = (
                f"{repeated} match more than one variable in {where}. "
                "Variable names must be unique; de-duplicate them before plotting."
            )
            raise AmbiguousVariableError(msg)

    def fetch_variable_columns(self, keys: Sequence[str]) -> list[pl.Series]:
        """
        Return one column of values per key, aligned to the observations.

        Raises
        ------
        VariableNotFoundError
            If any key is not present in the variable names.
        AmbiguousVariableError
            If any key matches more than one variable.
        KeyNotFoundError
            If the data object has no main expression matrix.
        """
        missing = [key for key in keys if key not in self._data.var_names]
        if missing:
            msg = f"Keys not found in variable names: {missing}"
            hint = _did_you_mean(missing, self._data.var_names)
            if hint:
                msg += f". {hint}"
            raise VariableNotFoundError(msg)
        self._require_unique_variables(self._data.var_names, keys, "the data")
        self._require_matrix(self._data, keys, "the data")

        # Index `X` directly: an AnnData view also slices `.raw`, copying all of it.
        positions = self._data.var_names.get_indexer_for(list(keys))
        matrix = self._data.X[:, positions]  # ty: ignore[not-subscriptable]
        if issparse(matrix):
            matrix = matrix.toarray()  # ty:ignore[missing-union-attribute]
        else:
            matrix = np.asarray(matrix)

        return [pl.Series(key, matrix[:, index]) for index, key in enumerate(keys)]


class _MuDataContainer(_Container):
    """
    Container for a multimodal object, routing variables to their modality.

    Notes
    -----
    Internal, see `_Container`. Metadata, identifiers and embeddings are read at
    the container level only: modality-level observation and variable columns
    are already present there, prefixed as `modality:column`.
    """

    __slots__ = ()

    # Narrows the base declaration so `.mod` / `.obsmap` resolve. Safe: `_data`
    # is only assigned in `__init__`, which this subclass receives a MuData for.
    _data: MuData  # ty: ignore[incompatible-mutable-override]

    def modality_names(self) -> list[str]:
        return list(self._data.mod)

    def select_modality(self, modality: str | None) -> AnnData:
        available = self.modality_names()
        if modality is None:
            if len(available) != 1:
                msg = f"`modality` is required for this data object. Available: {available}."
                raise KeyNotFoundError(msg)
            modality = available[0]
        elif modality not in self._data.mod:
            msg = f"Unknown modality `{modality}`. Available: {available}."
            hint = _did_you_mean(modality, available)
            if hint:
                msg += f" {hint}"
            raise KeyNotFoundError(msg)
        part = self._data.mod[modality]
        if not isinstance(part, AnnData):
            # A modality may itself be multimodal; nesting is out of scope.
            raise _unsupported_data_type(part, AnnData)
        return part

    def modality_column(self, modality: str | None, column: str) -> str:
        """
        Return `column` as the selected modality names it.

        Raises
        ------
        AmbiguousColumnError
            If a bare `column` names both a container column and a column of
            the modality.

        Notes
        -----
        A container carries modality columns prefixed as `modality:column`,
        while the modality itself holds them unprefixed. Callers that hand a
        container-level column name to a single modality translate it here. A
        bare name the container also holds is its own column, unrelated to the
        modality's, so translating it would pair one column's groups with
        results computed on another.
        """
        if modality is None and len(self._data.mod) == 1:
            modality = next(iter(self._data.mod))  # the one `select_modality` picks
        prefix = f"{modality}:"
        if column.startswith(prefix):
            return column.removeprefix(prefix)
        if (
            column in self._data.obs.columns
            and modality is not None
            and modality in self._data.mod
            and column in self._data.mod[modality].obs.columns
        ):
            msg = (
                f"`group_by={column!r}` is ambiguous: the container has its own `{column}` "
                f"column and modality `{modality}` has another one. Results stored in the "
                f"modality (rankings, dendrograms) describe the modality's column, so pass "
                f"`group_by='{prefix}{column}'`. The container's `{column}` cannot be used "
                "with results stored in a modality."
            )
            raise AmbiguousColumnError(msg)
        return column

    def container_column(self, modality: str | None, column: str) -> str:
        """
        Return the container's name for a column of the selected modality.

        Raises
        ------
        KeyNotFoundError
            If the column has no counterpart on the container, or `modality` is
            omitted on an object with several modalities.

        Notes
        -----
        The inverse of `modality_column`. The qualified `modality:column` form
        wins whenever it exists, because that is the modality's own column: a
        container can carry an unrelated global column under the bare name, so
        preferring the bare name would silently group results by the wrong
        clustering.
        """
        if modality is None:
            if len(self._data.mod) != 1:
                msg = (
                    "`modality` is required for this data object. "
                    f"Available: {self.modality_names()}."
                )
                raise KeyNotFoundError(msg)
            modality = next(iter(self._data.mod))  # the one `select_modality` picks
        qualified = f"{modality}:{column}"
        columns = self._data.obs.columns
        if qualified in columns:
            return qualified
        if column in columns:
            return column
        msg = (
            f"Column `{column}` of modality `{modality}` has no counterpart on the "
            f"container (looked for `{qualified}` and `{column}`)."
        )
        raise KeyNotFoundError(msg)

    def observation_embeddings(self) -> dict[str, NDArray]:
        return self._without_modality_masks(self._data.obsm)

    def variable_embeddings(self) -> dict[str, NDArray]:
        return self._without_modality_masks(self._data.varm)

    def _without_modality_masks(self, embeddings) -> dict[str, NDArray]:
        """
        Drop the boolean membership masks stored alongside the real embeddings.

        Notes
        -----
        A multimodal container keys one mask per modality in both `obsm` and
        `varm`. Left in, they would surface as junk single-column dimensions in
        every frame.
        """
        modalities = set(self._data.mod)
        return {
            name: _as_array(value) for name, value in embeddings.items() if name not in modalities
        }

    def owns_variable(self, key: str) -> bool:
        modality, separator, name = key.partition(":")
        if separator and modality in self._data.mod and name in self._data.mod[modality].var_names:
            return True
        # Fall back to the literal name: some datasets store variable names that
        # already carry the prefix (`rna:SAMD11`), and ATAC peak names contain
        # colons of their own (`chr1:1000-2000`).
        return any(key in part.var_names for part in self._data.mod.values())

    def resolve_variable(self, key: str) -> tuple[str, str]:
        """
        Resolve `key` to its owning modality.

        Raises
        ------
        VariableNotFoundError
            If the key names no variable in any modality.
        AmbiguousVariableError
            If the literal key is owned by more than one modality.

        Notes
        -----
        A qualified `modality:name` key selects the modality explicitly and is
        tried first. Otherwise the key is matched literally, and must then be
        owned by exactly one modality. The qualified reading cannot be the only
        one: variable names may themselves contain colons, either because the
        dataset stores them already prefixed (`rna:SAMD11`) or because they are
        ATAC peaks (`chr1:1000-2000`). Both fall through to the literal match.
        """
        modality, separator, name = key.partition(":")
        is_qualified = bool(separator) and modality in self._data.mod
        if is_qualified and name in self._data.mod[modality].var_names:
            return modality, name

        owners = [candidate for candidate, part in self._data.mod.items() if key in part.var_names]
        if not owners:
            if is_qualified:
                msg = f"`{name}` not found in the variable names of modality `{modality}`."
                hint = _did_you_mean(name, self._data.mod[modality].var_names)
                if hint:
                    msg += f" {hint}"
                raise VariableNotFoundError(msg)
            msg = (
                f"Keys not found in variable names: [{key!r}]. "
                f"Searched modalities: {self.modality_names()}."
            )
            hint = _did_you_mean(
                key, [name for part in self._data.mod.values() for name in part.var_names]
            )
            if hint:
                msg += f" {hint}"
            raise VariableNotFoundError(msg)
        if len(owners) > 1:
            qualified = [f"{owner}:{key}" for owner in owners]
            msg = (
                f"`{key}` is present in more than one modality. "
                f"Qualify it with one of: {qualified}."
            )
            raise AmbiguousVariableError(msg)
        return owners[0], key

    def fetch_variable_columns(self, keys: Sequence[str]) -> list[pl.Series]:
        return [self._variable_column(key) for key in keys]

    def _variable_column(self, key: str) -> pl.Series:
        """
        Pull one variable from its modality, aligned to the container observations.

        Notes
        -----
        Observations absent from the owning modality surface as NaN.
        """
        modality, name = self.resolve_variable(key)
        part = self._data.mod[modality]
        self._require_unique_variables(part.var_names, [name], f"modality `{modality}`")
        self._require_matrix(part, [name], f"modality `{modality}`")
        matrix = part.X[:, part.var_names.get_indexer_for([name])]  # ty: ignore[not-subscriptable]
        if issparse(matrix):
            matrix = matrix.toarray()  # ty:ignore[missing-union-attribute]
        values = np.asarray(matrix).reshape(-1)

        # `obsmap` holds 1-based positions into the modality, 0 meaning the
        # observation is absent from it.
        positions = np.asarray(self._data.obsmap[modality]).reshape(-1)
        present = positions > 0

        # Promote from the source dtype rather than hardcoding float64: `X` is
        # float32 in most single-cell data, and hardcoding would double every
        # column. Integer counts still widen to float64, which float32 cannot
        # represent exactly beyond 2**24.
        dtype = np.promote_types(values.dtype, np.float32)
        aligned = np.full(self._data.n_obs, np.nan, dtype=dtype)
        aligned[present] = values[positions[present] - 1]

        return pl.Series(key, aligned)


class _AtlasNames:
    """
    The names of the installed cytoplex.

    Notes
    -----
    cytoplex 0.4 calls genes features, in its functions, its columns and its schema.
    Typed as `Any`: the names of only one version are in the installed stubs.
    """

    def __init__(self, data: Any) -> None:
        import cytoplex

        module: Any = cytoplex
        self.renamed = renamed = hasattr(data, "count_features")
        self.identifier = "feature_id" if renamed else "gene_id"
        self.axis = "features" if renamed else "genes"
        self.column = module.feature_column if renamed else module.gene_column
        self.count = data.count_features if renamed else data.count_genes
        self.mean_counts = module.qc.feature_mean_counts if renamed else module.qc.gene_mean_counts

    def table(self, data: Any) -> Any:
        """Return the lazy table of the genes of `data`."""
        return data.features if self.renamed else data.genes

    def with_gene_columns(self, data: Any, **columns: Any) -> Any:
        """Return the genes of `data` with computed columns."""
        add = data.with_features if self.renamed else data.with_genes
        return self.table(add(**columns))

    def expression(self, data: Any, identifier: str) -> Any:
        """Return the expression of one gene in the default layer."""
        import cytoplex

        module: Any = cytoplex
        if self.renamed:
            # With its layer, the name is never taken for an observation column.
            return module.col(identifier, layer=data.default_layer)
        return module.gene_expression(identifier)

    def readable(self, data: Any) -> pl.DataFrame:
        """Return the names the plan can read: `name`, `kind` and `symbol`."""
        if self.renamed:
            return data.names()
        return data.features().rename({"feature": "name"})

    def pull(self, data: Any, identifiers: list[str], *, layer: str) -> pl.DataFrame:
        """Return the values of genes, one column each."""
        pull = data.pull_features if self.renamed else data.pull_genes
        return pull(identifiers, layer=layer)


class _AtlasContainer(_Container):
    """
    Container for a cytoplex Atlas, a lazy plan over an on-disk store.

    Notes
    -----
    Internal, see `_Container`. Reading data runs the plan, so names, columns
    and embedding widths are answered from its schema, and
    `read_observations` fetches everything a frame needs in a single run. The
    expression matrix is never read whole: only the requested variables are.

    Variables are named by gene ID. A gene symbol works too when it belongs to
    exactly one gene.
    """

    __slots__ = ("_names", "_variable_names", "_variable_table")

    _data: Atlas  # ty: ignore[incompatible-attribute-override]

    def __init__(self, data: Atlas) -> None:
        self._data = data
        self._names = _AtlasNames(data)
        self._variable_table: pl.DataFrame | None = None
        self._variable_names: pd.Index | None = None

    def _variables(self) -> pl.DataFrame:
        """Return the gene IDs and symbols (`id`, `symbol`) the plan can read, from its schema."""
        if self._variable_table is None:
            # Features are named `layer:gene_id`, where a gene ID can contain colons itself.
            self._variable_table = (
                self._names.readable(self._data)
                .filter(pl.col("kind").is_in(["gene", "feature"]))
                .select(pl.col("name").str.replace("^[^:]*:", "").alias("id"), "symbol")
                .unique("id", keep="first", maintain_order=True)
            )
        return self._variable_table

    def observation_metadata(self) -> pd.DataFrame:
        return self._data.cells.to_polars().to_pandas().set_index("cell_id")

    @property
    def variable_id_column(self) -> str:
        """The gene ID column's name: `gene_id`, or `feature_id` from cytoplex 0.4 on."""
        return self._names.identifier

    def variable_table(self) -> pl.DataFrame:
        """Return the table of the genes, with their IDs."""
        return self._names.table(self._data).to_polars()

    def variable_metadata(self) -> pd.DataFrame:
        return self.variable_table().to_pandas().set_index(self.variable_id_column)

    def observation_columns(self) -> pd.Index:
        return pd.Index([name for name in self._data.cells.names() if name != "cell_id"])

    def variable_columns(self) -> pd.Index:
        return pd.Index(
            [
                name
                for name in self._names.table(self._data).names()
                if name != self._names.identifier
            ]
        )

    def observation_names(self) -> pd.Index:
        return pd.Index(self._data.cell_ids().to_list())

    def variable_names(self) -> pd.Index:
        """Return every name a variable answers to: the gene IDs, then the symbols."""
        if self._variable_names is None:
            table = self._variables()
            names = [*table["id"], *table["symbol"].drop_nulls()]
            self._variable_names = pd.Index(names).unique()
        return self._variable_names

    def n_observations(self) -> int:
        return self._data.count_cells()

    def _require_observation_column(self, column: str) -> None:
        """Raise `KeyNotFoundError` when `column` is not an observation column."""
        columns = self.observation_columns()
        if column not in columns:
            hint = _did_you_mean(column, columns)
            msg = f"`group_by={column!r}` is not an observation column of the `Atlas`."
            raise KeyNotFoundError(
                f"{msg} {hint}" if hint else f"{msg} Available: {list(columns)}."
            )

    def _display_names(self) -> dict[str, str]:
        """Return the name of each gene ID: its symbol when that names this gene only, or the ID."""
        table = self._variables()
        identifiers = set(table["id"])
        counts = table["symbol"].value_counts()
        repeated = set(counts.filter(pl.col("count") > 1)["symbol"])
        return {
            identifier: identifier
            if not symbol or symbol in repeated or symbol in identifiers
            else symbol
            for identifier, symbol in table.iter_rows()
        }

    def ranking(
        self,
        group_by: str | None,
        *,
        modality: str | None = None,
        ranking_key: str = "rank_genes_groups",
        detection_rates_of: Sequence[str] = (),
        options: Mapping[str, Any] | None = None,
    ) -> AnnData:
        """
        Rank the genes of each group and return the result as a stored ranking.

        Parameters
        ----------
        group_by : str | None
            Observation column whose values are the groups.
        modality : str | None, default=None
            Rejected, an Atlas has no modalities.
        ranking_key : str, default='rank_genes_groups'
            Key to store the ranking under.
        detection_rates_of : Sequence[str], default=()
            Groups to add detection rates for (the fraction of a group's cells
            with a non-zero value), in one more run of the plan for each.
        options : Mapping[str, Any] | None, default=None
            Arguments of the Atlas's own ranking.

        Returns
        -------
        AnnData
            An object without cells that holds only the ranking.

        Raises
        ------
        InvalidArgumentError
            If `group_by` is missing, or the Atlas refuses the ranking.
        KeyNotFoundError
            If `group_by` is not an observation column.

        Notes
        -----
        Genes are named by symbol when the symbol belongs to one gene, else by ID.
        """
        from cytoplex.errors import CytoplexError

        self.select_modality(modality)
        if group_by is None:
            msg = (
                "An `Atlas` stores no gene ranking, so the genes are ranked on request. "
                f"Pass the column to rank by as `group_by`, one of: {list(self.observation_columns())}."
            )
            raise InvalidArgumentError(msg)
        self._require_observation_column(group_by)
        options = dict(options or {})
        try:
            ranked = self._data.rank_genes_groups(group_by, **options).collect()
        # Polars wraps an error raised while the ranking runs in its own. A `TypeError`
        # is an argument the Atlas's ranking does not take.
        except (CytoplexError, pl.exceptions.ComputeError, TypeError) as error:
            msg = f"The `Atlas` cannot rank genes by `{group_by}`: {error}"
            raise InvalidArgumentError(msg) from error

        display_names = self._display_names()
        ranked = ranked.with_columns(
            pl.col("group").cast(pl.String),
            pl.col(self._names.identifier)
            .replace_strict(display_names, return_dtype=pl.String)
            .alias("name"),
        )
        groups = ranked["group"].unique(maintain_order=True).to_list()
        parts = [ranked.filter(pl.col("group") == group) for group in groups]
        record: dict[str, Any] = {"params": {"groupby": group_by, **options}}
        for field, column, dtype in (
            ("names", "name", object),
            ("scores", "statistic", np.float64),
            ("logfoldchanges", "log_fold_change", np.float64),
            ("pvals", "p_value", np.float64),
            ("pvals_adj", "adjusted_p_value", np.float64),
        ):
            record[field] = np.rec.fromarrays(
                [part[column].to_numpy() for part in parts],
                dtype=[(group, dtype) for group in groups],
            )
        if detection_rates_of:
            record["pts"] = pd.DataFrame(
                {
                    group: self._detection_rates(group_by, group, layer=options.get("layer"))
                    for group in detection_rates_of
                    if group in groups
                }
            ).rename(index=display_names)
        return AnnData(uns={ranking_key: record})

    def _detection_rates(self, group_by: str, group: str, *, layer: str | None) -> pd.Series:
        """Return the fraction of the cells of `group` in which each gene ID is non-zero."""
        from cytoplex import cell_column, qc

        # Compare with the stored value: `group` is its text form (e.g. "1" of an integer column).
        values = self._data.pull(group_by).unique().drop_nulls().to_list()
        # A boolean is named in lower case.
        value = next(value for value in values if group in (str(value), str(value).lower()))
        cells = self._data.filter(cell_column(group_by) == value)
        genes = self._names.with_gene_columns(
            cells, cellestial_detected=qc.cells_detected(layer=layer)
        )
        table = genes.to_polars()
        fractions = table["cellestial_detected"] / cells.count_cells()
        return pd.Series(fractions.to_numpy(), index=table[self._names.identifier].to_list())

    def dendrogram(
        self, group_by: str, *, modality: str | None = None, use_key: str | None = None
    ) -> AnnData:
        """
        Cluster the groups by their mean PCA position and return the stored dendrogram.

        Raises
        ------
        InvalidArgumentError
            If fewer than two groups have cells.
        KeyNotFoundError
            If `use_key` names a stored dendrogram, `group_by` is not an
            observation column, or the Atlas has no `X_pca` embedding.

        Notes
        -----
        Equals the dendrogram computed for an object with the same PCA. Cells
        without a group and groups without cells are left out.
        """
        self.select_modality(modality)
        if use_key is not None:
            msg = (
                f"`dendrogram_key={use_key!r}` was given but an `Atlas` stores no dendrograms. "
                "Drop the argument to compute one."
            )
            raise KeyNotFoundError(msg)
        self._require_observation_column(group_by)
        widths = self.observation_embedding_widths()
        if "X_pca" not in widths:
            msg = (
                "A dendrogram is computed from the PCA, but the `Atlas` has no embedding named "
                f"`X_pca` (it has {list(widths)}). Add one with `data.pca(seed=0)` or "
                "`data.with_embedding('X_pca', values)`, or set `dendrogram=False`."
            )
            raise KeyNotFoundError(msg)
        import scanpy as sc

        _, groups, *components = self.read_observations(
            [group_by], [("X_pca", index) for index in range(widths["X_pca"])]
        )
        present = groups.is_not_null()
        labels = groups.filter(present)
        if not isinstance(labels.dtype, pl.Enum):
            order = labels.unique().sort().cast(pl.String).to_list()
            labels = labels.cast(pl.String).cast(pl.Enum(order))
        if labels.n_unique() < 2:
            msg = (
                f"A dendrogram needs at least two groups, but `{group_by}` has "
                f"{labels.n_unique()} with cells. Set `dendrogram=False`."
            )
            raise InvalidArgumentError(msg)
        observations = pd.DataFrame({group_by: labels.to_pandas().cat.remove_unused_categories()})
        observations.index = observations.index.astype(str)
        holder = AnnData(obs=observations)
        holder.obsm["X_pca"] = pl.DataFrame(components).filter(present).to_numpy()
        sc.tl.dendrogram(holder, groupby=group_by, use_rep="X_pca")
        return holder

    def pca_variance_ratio(self, use_key: str) -> NDArray:
        """
        Return the variance ratio of each component of a PCA.

        Raises
        ------
        KeyNotFoundError
            If there is no such PCA, or it was stored without its variances.

        Notes
        -----
        `use_key` is the name of the embedding, with or without its `X_` prefix.
        """
        from cytoplex.errors import CytoplexError

        widths = self.observation_embedding_widths()
        name = use_key if use_key in widths else f"X_{use_key}"
        if name not in widths:
            msg = (
                f"`pca_key={use_key!r}` names no embedding of the `Atlas` (it has {list(widths)}). "
                "Pass the name of a PCA, or compute one with `data.pca(seed=0)`."
            )
            raise KeyNotFoundError(msg)
        try:
            return self._data.embedding(name).variance_ratio()["variance_ratio"].to_numpy()
        except CytoplexError as error:
            msg = (
                f"The embedding `{name}` of the `Atlas` has no variance ratios: {error}\n"
                "Compute them with `data.pca(seed=0)`."
            )
            raise KeyNotFoundError(msg) from error

    def highest_expressed(self, n: int) -> pl.DataFrame:
        """
        Return the percentage of each cell's total in the `n` genes with the highest mean percentage.

        Raises
        ------
        InvalidArgumentError
            If `n` exceeds the number of genes, or the Atlas cannot compute the percentages.

        Notes
        -----
        Genes are in descending order of their mean, named as in `ranking`.
        """
        from cytoplex.errors import CytoplexError

        available = self._names.count()
        if n > available:
            msg = f"Requested n={n} genes, but only {available} genes available in data."
            raise InvalidArgumentError(msg)
        layer = "cellestial_percentage"
        try:
            percentages = self._data.normalize_total(100, into=layer)
            table = self._names.with_gene_columns(
                percentages, cellestial_mean=self._names.mean_counts(layer=layer)
            ).to_polars()
            top = np.argsort(table["cellestial_mean"].to_numpy())[::-1][:n]
            frame = self._names.pull(
                percentages, table[self._names.identifier][top].to_list(), layer=layer
            )
        except CytoplexError as error:
            msg = f"The `Atlas` cannot compute the percentage of each gene: {error}"
            raise InvalidArgumentError(msg) from error
        return frame.drop("cell_id").rename(self._display_names(), strict=False)

    def _embedding_widths(self, axis: str) -> dict[str, int]:
        return {
            embedding["name"]: embedding["width"]
            for embedding in self._data.schema()["embeddings"]
            if embedding["axis"] == axis
        }

    def observation_embedding_widths(self) -> dict[str, int]:
        return self._embedding_widths("cells")

    def observation_embeddings(self) -> dict[str, NDArray]:
        return {
            name: self._data.embedding(name).to_numpy() for name in self._embedding_widths("cells")
        }

    def variable_embeddings(self) -> dict[str, NDArray]:
        return {
            name: self._data.embedding(name).to_numpy()
            for name in self._embedding_widths(self._names.axis)
        }

    def owns_variable(self, key: str) -> bool:
        return key in self.variable_names()

    def resolve_variable(self, key: str) -> tuple[None, str]:
        """
        Resolve `key`, a gene ID or a symbol, to a gene ID.

        Raises
        ------
        VariableNotFoundError
            If `key` is neither a gene ID nor a symbol.
        AmbiguousVariableError
            If `key` is the symbol of more than one gene.

        Notes
        -----
        A gene ID wins over another gene's symbol, so every gene stays reachable.
        """
        if key not in self.variable_names():
            msg = f"Keys not found in variable names (gene IDs and symbols): [{key!r}]"
            hint = _did_you_mean(key, self.variable_names())
            if hint:
                msg += f". {hint}"
            raise VariableNotFoundError(msg)
        table = self._variables()
        if key in table["id"]:
            return None, key
        owners = table.filter(pl.col("symbol") == key)["id"].to_list()
        if len(owners) > 1:
            msg = (
                f"`{key}` is the symbol of more than one gene. Pass the gene ID instead, "
                f"one of: {owners}."
            )
            raise AmbiguousVariableError(msg)
        return None, owners[0]

    def fetch_variable_columns(self, keys: Sequence[str]) -> list[pl.Series]:
        return self.read_observations(variable_keys=keys)[1:]

    def readable_observation_columns(self) -> list[str]:
        """
        Return the observation columns a plan can still read.

        Notes
        -----
        A later step of the plan can make a stored column stale (a QC total
        after genes are filtered out). Reading the whole table leaves such
        columns out; reading one by name raises.
        """
        from cytoplex import cell_column
        from cytoplex.errors import StaleColumnError

        readable = []
        for name in self.observation_columns():
            try:
                self._data.resolve(cell_column(name))
            except StaleColumnError:
                continue
            readable.append(name)
        return readable

    def require_readable_variable_columns(self, names: Sequence[str]) -> None:
        """
        Reject variable columns that a later step of the plan made stale.

        Raises
        ------
        KeyNotFoundError
            If a column can no longer be read.
        """
        from cytoplex.errors import StaleColumnError

        for name in names:
            try:
                self._data.resolve(self._names.column(name))
            except StaleColumnError as error:
                msg = f"The `Atlas` cannot provide the requested columns: {error}"
                raise KeyNotFoundError(msg) from error

    def read_observations(
        self,
        metadata_columns: Sequence[str] = (),
        dimensions: Sequence[tuple[str, int]] = (),
        variable_keys: Sequence[str] = (),
    ) -> list[pl.Series]:
        """
        Return the cell IDs and the requested columns, running the plan once.

        Parameters
        ----------
        metadata_columns : Sequence[str]
            Observation metadata columns.
        dimensions : Sequence[tuple[str, int]]
            Embedding dimensions, as the embedding's name and the 0-based dimension.
        variable_keys : Sequence[str]
            Gene IDs or symbols.

        Returns
        -------
        list[pl.Series]
            The cell IDs, then one series per request in the order given.
            Variables are named as requested and dimensions `NAME1`, `NAME2`, ...

        Raises
        ------
        VariableNotFoundError
            If a variable key is neither a gene ID nor a symbol.
        AmbiguousVariableError
            If a variable key is the symbol of more than one gene.
        KeyNotFoundError
            If the plan cannot read a request: it has no default layer, or an
            earlier step removed a gene or made a column stale.
        """
        from cytoplex.errors import ResolutionError, StaleColumnError

        features = [
            *(f"meta:{name}" for name in metadata_columns),
            *(f"{name}:{index}" for name, index in dimensions),
        ]
        # Numbered names, since a key could clash with an argument of `select`.
        expressions = {
            f"variable_{index}": self._names.expression(self._data, self.resolve_variable(key)[1])
            for index, key in enumerate(variable_keys)
        }
        if not features and not expressions:
            return [self._data.cell_ids()]
        try:
            frame = self._data.select(*features, **expressions)
        except (ResolutionError, StaleColumnError) as error:
            msg = f"The `Atlas` cannot provide the requested columns: {error}"
            raise KeyNotFoundError(msg) from error

        names = [
            "cell_id",
            *metadata_columns,
            *(f"{name.upper()}{index + 1}" for name, index in dimensions),
            *variable_keys,
        ]
        return [
            series.alias(name) for series, name in zip(frame.get_columns(), names, strict=True)
        ]


def _container(data: object) -> _Container:
    """
    Return the container view for `data`.

    Raises
    ------
    UnsupportedDataTypeError
        If `data` is not a supported single-cell data object.
    """
    if isinstance(data, MuData):
        return _MuDataContainer(data)
    if isinstance(data, AnnData):
        return _Container(data)
    if _is_atlas(data):
        return _AtlasContainer(data)
    raise _unsupported_data_type(data, AnnData, MuData, "Atlas")
