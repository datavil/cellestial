"""Dendrograms are computed without scanpy and equal the ones scanpy computes."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from ggrust import ggplot
from scipy.sparse import csr_matrix, issparse

import cellestial as cl
from cellestial.util.dendrogram import _dendrogram_info
from cellestial.util.errors import CellestialWarning, InvalidArgumentError, KeyNotFoundError

GROUP = "cell_type_lvl1"
GENES = ["CD3D", "MS4A1", "LYZ", "NKG7"]
PLOTS = {
    "dotplot": lambda data: cl.dotplot(data, GENES, GROUP, dendrogram=True),
    "heatmap": lambda data: cl.heatmap(data, GENES, GROUP, dendrogram=True),
    "matrixplot": lambda data: cl.matrixplot(data, GENES, GROUP, dendrogram=True),
    "stacked_violin": lambda data: cl.stacked_violin(data, GENES, GROUP, dendrogram=True),
    "tracksplot": lambda data: cl.tracksplot(data, GENES, GROUP, dendrogram=True),
    "annotated_heatmap": lambda data: cl.annotated_heatmap(
        data, GENES, group_by=GROUP, dendrogram=True
    ),
}


@pytest.fixture
def local(adata) -> AnnData:
    """A copy of the bone marrow dataset without stored dendrograms."""
    copy = adata.copy()
    for key in [key for key in copy.uns if key.startswith("dendrogram")]:
        del copy.uns[key]
    return copy


@pytest.fixture
def without_scanpy(monkeypatch) -> None:
    """Make `import scanpy` fail."""
    monkeypatch.setitem(sys.modules, "scanpy", None)
    with pytest.raises(ImportError):
        __import__("scanpy")


def _assert_equals_scanpy(computed: dict, expected: dict) -> None:
    assert list(computed["categories_ordered"]) == list(expected["categories_ordered"])
    assert list(computed["categories_idx_ordered"]) == list(expected["categories_idx_ordered"])
    np.testing.assert_allclose(computed["linkage"], expected["linkage"], atol=1e-5)
    np.testing.assert_allclose(
        computed["correlation_matrix"], expected["correlation_matrix"], atol=1e-5
    )
    for name in ("icoord", "dcoord"):
        np.testing.assert_allclose(
            computed["dendrogram_info"][name], expected["dendrogram_info"][name], atol=1e-5
        )
    assert expected.keys() <= computed.keys()


@pytest.mark.parametrize("group_by", [GROUP, "leiden"])
@pytest.mark.parametrize("n_variables", [None, 51, 50, 10])
def test_equals_scanpy(local, group_by, n_variables):
    """The PCA is used above 50 variables and the expression up to them."""
    # Genes with counts, so that the groups differ in them.
    order = np.argsort(np.asarray(local.X.sum(axis=0)).ravel())[::-1]
    data = local[:, order[:n_variables]].copy()
    if issparse(data.X):
        data.X = data.X.toarray()
    expected = sc.tl.dendrogram(data, group_by, inplace=False)
    _assert_equals_scanpy(_dendrogram_info(data, group_by), expected)
    assert data.uns[f"dendrogram_{group_by}"]["use_rep"] == (
        "X" if (n_variables or 99) <= 50 else "X_pca"
    )
    if n_variables == 10:
        data.X = csr_matrix(data.X)
        del data.uns[f"dendrogram_{group_by}"]
        _assert_equals_scanpy(_dendrogram_info(data, group_by), expected)


def test_missing_groups_are_left_out(local):
    """Cells without a group do not change the clustering, as in scanpy."""
    local.obs[GROUP] = local.obs[GROUP].where(np.arange(local.n_obs) % 5 != 0)
    expected = sc.tl.dendrogram(local, GROUP, inplace=False)
    _assert_equals_scanpy(_dendrogram_info(local, GROUP), expected)


@pytest.mark.parametrize("matrix_type", [np.asarray, csr_matrix])
def test_missing_values_are_left_out(matrix_type):
    """Missing expression values are left out of the means, dense or sparse."""
    values = np.random.default_rng(0).poisson(2, (60, 20)).astype("float32")
    values[0, 0] = values[25, 3] = np.nan
    groups = pd.DataFrame({"group": pd.Categorical(list("abc") * 20)}, index=map(str, range(60)))
    expected = sc.tl.dendrogram(AnnData(values, obs=groups), "group", inplace=False)
    computed = _dendrogram_info(AnnData(matrix_type(values), obs=groups), "group")
    _assert_equals_scanpy(computed, expected)


def test_scanpy_can_draw_the_stored_dendrogram(local):
    """The stored structure stays the one scanpy reads."""
    _dendrogram_info(local, GROUP)
    sc.pl.dendrogram(local, GROUP, show=False)


@pytest.mark.usefixtures("without_scanpy")
@pytest.mark.parametrize("name", PLOTS)
def test_plots_without_scanpy(local, name):
    """Every plot with `dendrogram=` works when scanpy is not installed."""
    plot = PLOTS[name](local)
    assert plot.to_svg()
    assert f"dendrogram_{GROUP}" in local.uns


@pytest.mark.usefixtures("without_scanpy")
@pytest.mark.parametrize("name", PLOTS)
def test_atlas_plots_without_scanpy(local, tmp_path, name):
    """An Atlas with a PCA is clustered without scanpy too."""
    cytoplex = pytest.importorskip("cytoplex")
    source = local[:, GENES].copy()
    source.uns = {}
    source.write_h5ad(tmp_path / "source.h5ad")
    atlas = cytoplex.scan(tmp_path / "source.h5ad").with_default_layer("counts")
    atlas = atlas.with_embedding("X_pca", np.ascontiguousarray(local.obsm["X_pca"]))
    assert PLOTS[name](atlas).to_svg()


@pytest.mark.usefixtures("without_scanpy")
def test_text_groups_of_few_genes():
    """The example of issue 91."""
    generator = np.random.default_rng(0)
    data = AnnData(
        generator.poisson(2, (60, 3)).astype("float32"),
        obs=pd.DataFrame({"group": ["a", "b", "c"] * 20}, index=[f"c{i}" for i in range(60)]),
        var=pd.DataFrame(index=["G1", "G2", "G3"]),
        obsm={"X_umap": generator.normal(size=(60, 2))},
    )
    assert isinstance(
        cl.dotplot(data, ["G1", "G2", "G3"], "group", dendrogram=True), type(ggplot())
    )


def test_without_a_pca_all_variables_are_compared(local):
    """No PCA is computed for the user, the expression is compared instead, with a warning."""
    del local.obsm["X_pca"]
    with pytest.warns(CellestialWarning, match="no PCA"):
        computed = _dendrogram_info(local, GROUP)
    assert "X_pca" not in local.obsm
    if issparse(local.X):
        local.X = local.X.toarray()
    expected = sc.tl.dendrogram(local, GROUP, use_rep="X", inplace=False)
    _assert_equals_scanpy(computed, expected)


def test_uncomparable_groups(local):
    """Clusterings scipy cannot compute raise an error that names the column."""
    with pytest.raises(InvalidArgumentError, match=f"`{GROUP}`.*undefined"):
        _dendrogram_info(local[:, ["CD3D"]].copy(), GROUP)
    one = local[local.obs[GROUP] == "B Cells"].copy()
    one.obs[GROUP] = one.obs[GROUP].cat.remove_unused_categories()
    with pytest.raises(InvalidArgumentError, match="two groups"):
        _dendrogram_info(one, GROUP)
    empty = AnnData(obs=local.obs[[GROUP]])
    with pytest.raises(KeyNotFoundError, match="no expression matrix"):
        _dendrogram_info(empty, GROUP)
