# Cellestial

[![GitHub](https://img.shields.io/badge/GitHub-100000?style=flat&logo=github&logoColor=white)](https://github.com/DataVil/Cellestial)
[![PyPI](https://img.shields.io/pypi/v/cellestial?color=377eb8)](https://pypi.org/project/cellestial/)
[![codecov](https://codecov.io/gh/datavil/cellestial/branch/master/graph/badge.svg)](https://codecov.io/gh/datavil/cellestial)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-ff0000)](https://opensource.org/licenses/Apache-2.0)
[![Powered by Polars](https://img.shields.io/badge/Powered%20by-Polars-377eb8?logo=polars&logoColor=white)](https://www.pola.rs/)
[![Graphics: ggrust](https://img.shields.io/badge/Graphics-ggrust-FF00CC?logo=rust&logoColor=white)](https://ggrust.datavil.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21710311.svg)](https://doi.org/10.5281/zenodo.21710311)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/datavil/cellestial/master/assets/cellestial-logo-dark.svg">
  <img alt="Cellestial logo" src="https://raw.githubusercontent.com/datavil/cellestial/master/assets/cellestial-logo-light.svg" width="420">
</picture>

The __Grammar of Graphics__ for single-cell omics.

__Cellestial__ is an interactive and a highly customizable _Single-Cell_ & _Spatial_ omics data visualization library. Built on top of [ggrust](https://ggrust.datavil.org/) (a Rust implementation of ggplot2), it offers a ggplot-like layered and modular approach offering __high customizability__ and __publication-ready figures__.

Cellestial is highly integrated with scverse's [AnnData](https://github.com/scverse/anndata) with room for integration with any upcoming single-cell omics data type in the Python single-cell omics ecosystem.

Cellestial leverages the performance of [Polars](https://pola.rs/) ensuring speed and scalability.

__2.1 million cells, a 29 GB file, drawn in 1 second by cell class and 2.6 seconds by gene, with under 1 GB of memory.__ [See how it was measured](https://cellestial.datavil.org/performance.html#example-2-million-cells).

<p align="center">
  <img src="https://raw.githubusercontent.com/datavil/cellestial/master/assets/umap-brain.webp" alt="UMAP of 2.1 million nuclei of the human brain, colored by cell class" width="600">
</p>


## Installation

```bash
pip install cellestial
```

```bash
uv add cellestial
```

```bash
poetry add cellestial
```

To plot `SpatialData` objects, install the `spatial` extra, e.g. `pip install "cellestial[spatial]"`.

## Quickstart

Cellestial accepts a standard `AnnData` directly. The same function plots a categorical column or a gene, and everything composes through `+` like ggplot.

```python
from ggrust import *
import cellestial as cl

data = cl.datasets.bone_marrow(cache_directory="data")

cl.umap(
    data,
    key="cell_type_lvl1",
    axis_type="arrow",
    legend_ondata=True,
)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/datavil/cellestial/master/assets/first-umap.svg" alt="UMAP coloured by cell type" width="600">
</p>

A [cytoplex](https://github.com/datavil/cytoplex) `Atlas` (cytoplex 0.2.1 or later) works the same way. Only the columns a plot needs are read, so the expression matrix never has to fit in memory:

```python
import cytoplex as cp

atlas = cp.scan("pbmc3k.cpx").with_default_layer("log1p")

cl.violin(atlas, key="LYZ")
```

Every plot runs the Atlas's plan. For several plots, read once and share the frame:

```python
genes = ["LYZ", "CD14", "MS4A1"]
frame = cl.build_frame(atlas, variable_keys=genes, include_dimensions=2)

cl.umap(atlas, key="LYZ", frame=frame)
cl.umap(atlas, key="CD14", frame=frame)
```

An Atlas stores no rankings, so plots of marker genes rank them on request. Pass the column to rank by:

```python
cl.volcano(atlas, "B Cells", group_by="cell_type")
cl.dotplot(atlas, markers=True, group_by="cell_type")
```

## Examples

### Spatial omics

Overlay categorical labels or gene expression on tissue coordinates.

<details>
<summary><b>Show code</b></summary>

```python
import squidpy as sq

lymph_node = cl.datasets.human_lymph_node(cache_directory="data")
hne = sq.datasets.visium_hne_adata()

gggrid(
    [
        cl.spatial(lymph_node, key="clusters"),
        cl.spatial(hne, key="leiden"),
    ],
    ncol=2,
) + ggsize(1000, 400)
```

</details>

<p align="center">
  <img src="https://raw.githubusercontent.com/datavil/cellestial/master/assets/spatial-categorical.svg" alt="Spatial categorical overlay" width="800">
</p>

### Dimensionality reduction with layers

Cellestial ships single-cell-specific layers (`cluster_outlines`, `stream`, `arrow_axis`, `ondata_legend`) that compose with `+` like any geom.

<details>
<summary><b>Show code</b></summary>

```python
velocity_data = cl.datasets.pancreas(cache_directory="data")

outlined = cl.umap(
    data,
    key="cell_type_lvl1",
    axis_type="arrow",
    legend_ondata=True,
) + cl.cluster_outlines(groups=["Lymphocytes", "B Cells"])

streamed = cl.umap(
    velocity_data,
    key="clusters_coarse",
    axis_type="arrow",
    alpha=0.4,
    legend_ondata=True,
    ondata_color="black",
) + cl.stream()

gggrid([outlined, streamed])
```

</details>

<p align="center">
  <img src="https://raw.githubusercontent.com/datavil/cellestial/master/assets/dimensionality-layers.svg" alt="UMAP with cluster outlines and velocity stream" width="800">
</p>

### Marker genes

Heatmaps, dotplots, matrixplots and stacked violins share the same call shape and ship with built-in dendrograms and group bars.

<details>
<summary><b>Show code</b></summary>

```python
markers = [
    "PSAP", "LYZ", "CST3",          # Monocytes
    "CD79A", "CD79B",                # B cells
    "IL7R", "CD3D", "CD3E", "CD4",   # T cells (CD4+)
    "CD8A", "CD8B",                  # T cells (CD8+)
    "NKG7", "GNLY", "KLRD1",         # NK cells
    "HLA-DRA", "FCER1A",             # Dendritic cells
]

cl.heatmap(
    data,
    group_by="cell_type_lvl1",
    keys=markers,
    geom="raster",
    group_lines_size=0.5,
    group_lines_color="white",
    group_bars=True,
    group_bars_labels=True,
    dendrogram=True,
    dendrogram_size=1,
)
```

</details>

<p align="center">
  <img src="https://raw.githubusercontent.com/datavil/cellestial/master/assets/heatmap.svg" alt="Marker gene heatmap" width="700">
</p>

### Statistical comparisons

`cl.bracket` runs pairwise tests on a `cl.boxplot` or `cl.violin` and draws annotated significance brackets.

<details>
<summary><b>Show code</b></summary>

```python
cl.boxplot(
    data,
    key="CD3D",
    fill="cell_type_lvl1",
    threshold=0.1,
) + scale_fill_hue() + cl.bracket(
    y_padding=0.2,
    label="pvalue",
    comparisons=[
        ("Lymphocytes", "Monocytes"),
        ("Monocytes", "Erythroid"),
        ("Monocytes", "B Cells"),
    ],
)
```

</details>

<p align="center">
  <img src="https://raw.githubusercontent.com/datavil/cellestial/master/assets/boxplot-bracket.svg" alt="Boxplot with significance brackets" width="600">
</p>

### Ridge plots

Quick exploratory views of expression distributions across groups.

<details>
<summary><b>Show code</b></summary>

```python
cl.ridge(
    data,
    key="B2M",
    alpha=0.6,
    group_by="cell_type_lvl1",
) + scale_fill_hue()
```

</details>

<p align="center">
  <img src="https://raw.githubusercontent.com/datavil/cellestial/master/assets/ridge.svg" alt="Ridge plot of B2M expression" width="600">
</p>

## Migrating from Scanpy

Cellestial mirrors most of `scanpy.pl` with a few naming shifts:

- `color=` becomes `key=`.
- Multi-panel calls use a plural function (`cl.umaps`, `cl.violins`, ...).
- `groupby` becomes `group_by`, `var_names` becomes `keys`.
- Saving is a separate `cl.save(plot, "umap.png")` call.

See the [migration guide](https://cellestial.datavil.org/migrating_from_scanpy.html) for a side-by-side mapping.

## Documentation

- [Quickstart](https://cellestial.datavil.org/quickstart.html) — guided tour of the API.
- [Gallery](https://cellestial.datavil.org/gallery.html): plots of nine datasets with their code.
- [Features](https://cellestial.datavil.org/features.html) — tooltips, layers, grids, colors, faceting.
- [API reference](https://cellestial.datavil.org/API.html) — every function.
- [Migrating from Scanpy](https://cellestial.datavil.org/migrating_from_scanpy.html).

## Citation

If you use Cellestial, please cite:

```bibtex
@misc{https://doi.org/10.5281/zenodo.21710311,
  doi = {10.5281/ZENODO.21710311},
  url = {https://zenodo.org/doi/10.5281/zenodo.21710311},
  author = {Kosar, Zafer},
  title = {Cellestial: A grammar of graphics for single-cell omics},
  publisher = {Zenodo},
  year = {2026},
  copyright = {Apache License 2.0}
}
```

## License

Apache 2.0. See [LICENSE](LICENSE).
