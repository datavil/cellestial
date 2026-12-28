# Cellestial 1.1.2

Volcano and marker plots from a table of results, dendrograms without scanpy, and
fixes for gene IDs with colons and histogram tooltips.

## Highlights

- **Plot a table of results.** `volcano`, `volcanos` and `markers` take a polars
  DataFrame of differential expression results, such as the tables of cytoplex or
  PyDESeq2. Name its columns with `variable_column`, `logfoldchange_column`,
  `pvalue_column`, `score_column` and `group_column`.
- **Dendrograms without scanpy.** `dendrogram=True` works after a plain
  `pip install cellestial`.
- **The colors of groups.** `category_colors(n)` returns the default colors of `n`
  groups in the order the plots use them, for a legend or table of your own.

## Upgrade notes

- With `dendrogram=True`, data with more than 50 variables and no PCA is now
  clustered by the mean of all its variables, with a warning. Before, a PCA was
  computed and stored in the data. Compute a PCA first to cluster by it.
- The default tooltip of `histogram` and `histograms` also shows the count of a bar.

## Also fixed

- Gene IDs of an `Atlas` that contain a colon (`GeneID:54094`, `chr1:100-200`) can
  be plotted, and no longer break the plots that rank genes.
- Tooltips accept the names a plot computes, such as `..count..`.
- `histogram` and `histograms` use the `tooltips` they are given.

See `CHANGELOG.md` for details.
