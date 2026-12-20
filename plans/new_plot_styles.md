# New Plot Styles

> **Status: proposed** (2026-11-06). Builds on [feature_gaps.md](feature_gaps.md)
> and keeps its decisions: composition is a `bar` recipe, embedding density is a
> layer, co-expression blend is a frame helper.

## Placement rule

Each plot goes to the first of these four that fits:

1. **Param on an existing function.** Same frame, same x/y meaning; only
   encoding, filtering, faceting or a stat changes.
2. **Layer** (`DeferredLayer`). Something drawn on top of an existing plot
   that reads the built frame, like `stream` and `cluster_outlines`.
3. **Thin wrapper.** Same engine as an existing function but different
   required inputs, the way `expression` wraps `dimensional`.
4. **New function.** The data computation or the axes are different.

Math (densities, proportions, crosstabs) goes in a helper. The plot body only
maps columns to geoms and stays free of AnnData language.

## Definition of done (every step)

- Runs on `cl.datasets.pbmc3k(cache_directory="data")` and the output is
  checked visually.
- Tests added under `tests/`, and `poetry run pytest` passes.
- Exported from the subpackage `__init__` and `cellestial/__init__.py`
  (new public functions only).
- Row added to `plans/audit_AI.md`, with the verification columns left blank.
- `CHANGELOG.md` updated only if an existing signature changes in a breaking
  way.

## Phase 0: decisions before code

1. **Composition bar:** a documented recipe (`cl.bar(..., position="fill")`,
   per feature_gaps.md) or a `composition()` function with proportions and
   labels? Default: recipe plus a docs example.
2. **Embedding density variant:** contours per group, or scanpy-style filled
   density evaluated on the full extent? See feature_gaps.md section 3.
3. **Co-expression blend:** build the frame helper, or skip it? See
   feature_gaps.md section 4.

## Phase 1: params on existing functions

| Step | Change | Where | Verify |
|---|---|---|---|
| 1.1 | `dimensional(highlight=...)`: listed groups keep color, the rest are drawn grey underneath | `single/core/dimensional.py` | Highlighted cells render on top; `groups` still filters as before |
| 1.2 | `dimensional(split_by=...)`: facet by a categorical column | same | One panel per level, shared axes |
| 1.3 | `violin(split=True)`: requires `fill` with exactly 2 levels, drawn as two half violins | `single/core/distribution.py` | Check that lets-plot `show_half` exists first; raise a clear error for more than 2 levels |
| 1.4 | `heatmap(order_by=...)`: order cells by a continuous column such as pseudotime | `single/heatmap/heatmap.py` | Columns are monotonic in the order column; group bars still align |
| 1.5 | `dimensional(geom="bin2d")` for very large datasets | `single/core/dimensional.py` | Check whether lets-plot has a hex geom; otherwise use square bins |

Steps 1.1 to 1.5 must leave existing output unchanged (feedback: refactors
preserve behavior). Run the existing test suite before and after each step.

## Phase 2: layers and thin wrappers

| Step | Plot | Form | Where | Verify |
|---|---|---|---|---|
| 2.1 | Embedding density | `DeferredLayer` `cl.density(...)` added to a dimensional plot | `layers/` | Variant from Phase 0.2; comparable scale across groups |
| 2.2 | Trajectory graph (PAGA style) | `DeferredLayer`: nodes at cluster centroids, edges weighted by connectivity | `layers/` | Reuses the centroid code from `ondata_legend`; graph lookup stays in an AnnData helper |
| 2.3 | Co-expression blend | Frame helper returning a color column and a 2D legend | `util/` | Only if Phase 0.3 says build it |
| 2.4 | MA plot | `cl.ma(...)`, sharing threshold and color helpers with `volcano` | `single/differential/` | Same significant genes as `volcano` for the same thresholds |
| 2.5 | Pseudotime gene trends | `cl.trends(keys, pseudotime=...)`: long format plus a smoother | `single/common/` | One line per gene; raw points can be toggled |

## Phase 3: new functions

| Step | Plot | Where | Verify |
|---|---|---|---|
| 3.1 | `knee`: barcode rank plot | `single/quick/` | Log-log axes; optional cutoff line |
| 3.2 | `highly_variable`: mean against dispersion | `single/quick/` | Highlighted count matches the stored HVG flag |
| 3.3 | `pca_loadings`: top genes per PC | `single/quick/` | Gene order matches the loadings matrix |
| 3.4 | `rank_genes`: ranked gene scores per group | `single/differential/` | Same top genes as `markers` |
| 3.5 | `correlation_matrix`: group by group correlation | `single/heatmap/` | Symmetric, diagonal 1; optional dendrogram reuse |
| 3.6 | `contingency`: overlap of two labelings | `single/heatmap/` | Row sums equal group sizes; supports row normalization |
| 3.7 | `tracksplot` (from feature_gaps.md) | `single/heatmap/` | Read the annotated_heatmap overflow notes before using `gggrid` |
| 3.8 | `phase_portrait`: unspliced against spliced | next to `layers/stream.py` | Steady-state line matches scvelo's gamma |
| 3.9 | `neighborhood_enrichment`, `co_occurrence` | `spatial/` | Compare against squidpy output on a spatial dataset |
| 3.10 | Ligand-receptor dotplot | `single/heatmap/`, reusing `dotplot` internals | Reads an interaction table, not expression |
| 3.11 | `milo_beeswarm` | `single/differential/` | Reads a precomputed DA result table |

## Phase 4: hard in lets-plot (custom geometry)

Only after Phases 1 to 3. Each needs hand-built polygons or paths, so start
with a prototype notebook and decide whether it is worth shipping.

| Step | Plot | Main difficulty |
|---|---|---|
| 4.1 | `clustree` | Tree layout across resolutions |
| 4.2 | `sankey` / alluvial | Ribbon polygons between two stacked columns |
| 4.3 | `chord` | Arc and ribbon geometry in polar space |

## Suggested order

Phase 0, then 1.1 and 1.2 (the most requested), then 3.1 to 3.3 (small,
self-contained QC wins), then the rest of Phase 1, Phase 2, Phase 3 and
Phase 4.
