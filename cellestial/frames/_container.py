from __future__ import annotations

__lazy_modules__ = ["anndata", "mudata", "numpy", "pandas", "scipy.sparse"]

from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import polars as pl
from anndata import AnnData
from mudata import MuData
from scipy.sparse import issparse

from cellestial.util.errors import (
    AmbiguousColumnError,
    AmbiguousVariableError,
    KeyNotFoundError,
    UnsupportedDataTypeError,
    VariableNotFoundError,
    _did_you_mean,
    _unsupported_data_type,
)
from cellestial.util.utilities import _is_atlas

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cytoplex._cytoplex import Atlas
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

    __slots__ = ("_variable_names", "_variable_table")

    _data: Atlas  # ty: ignore[incompatible-attribute-override]

    def __init__(self, data: Atlas) -> None:
        self._data = data
        self._variable_table: pl.DataFrame | None = None
        self._variable_names: pd.Index | None = None

    def _variables(self) -> pl.DataFrame:
        """Return the gene IDs and symbols (`id`, `symbol`) the plan can read, from its schema."""
        if self._variable_table is None:
            # Features are named `layer:gene_id`; neither part can contain a colon.
            self._variable_table = (
                self._data.features()
                .filter(pl.col("kind") == "gene")
                .select(pl.col("feature").str.split(":").list.last().alias("id"), "symbol")
                .unique("id", keep="first", maintain_order=True)
            )
        return self._variable_table

    def observation_metadata(self) -> pd.DataFrame:
        return self._data.cells.to_polars().to_pandas().set_index("cell_id")

    def variable_metadata(self) -> pd.DataFrame:
        return self._data.genes.to_polars().to_pandas().set_index("gene_id")

    def observation_columns(self) -> pd.Index:
        return pd.Index([name for name in self._data.cells.names() if name != "cell_id"])

    def variable_columns(self) -> pd.Index:
        return pd.Index([name for name in self._data.genes.names() if name != "gene_id"])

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

    def select_modality(self, modality: str | None) -> AnnData:
        """
        Reject plots that read stored analysis results or the whole matrix.

        Raises
        ------
        UnsupportedDataTypeError
            Always: an Atlas holds neither.
        """
        msg = (
            "An `Atlas` stores no analysis results (gene rankings, PCA variance, dendrograms) "
            "and is not loaded whole, which this plot or option needs. Convert it first with "
            "`data = data.to_anndata(var_names='symbol')` and compute the results on that, or "
            "turn the option off (e.g. `dendrogram=False`, `markers=False`, no `modality`)."
        )
        raise UnsupportedDataTypeError(msg)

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
            name: self._data.embedding(name).to_numpy() for name in self._embedding_widths("genes")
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
        from cytoplex import gene_column
        from cytoplex.errors import StaleColumnError

        for name in names:
            try:
                self._data.resolve(gene_column(name))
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
        from cytoplex import gene_expression
        from cytoplex.errors import ResolutionError, StaleColumnError

        features = [
            *(f"meta:{name}" for name in metadata_columns),
            *(f"{name}:{index}" for name, index in dimensions),
        ]
        # Numbered names, since a key could clash with an argument of `select`.
        expressions = {
            f"variable_{index}": gene_expression(self.resolve_variable(key)[1])
            for index, key in enumerate(variable_keys)
        }
        if not features and not expressions:
            return [self._data.cell_ids()]
        try:
            frame = self._data.select(*features, **expressions)  # ty: ignore[invalid-argument-type]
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
