# Cellestial 1.1.0

New colors, points that size themselves, plots of data larger than memory, and a
fix for upside-down tissue images.

**If you plot tissue images, please upgrade.** `spatial` and `spatials` drew the
image upside down behind the spots, in every version since 0.61.0. The spots
themselves were correct.

## Highlights

- **New default colors.** A cell type now has the same color in UMAPs, tissue
  plots, bar plots, scatter plots and the group bars of heatmaps. Expression runs
  from grey to dark blue, and heatmaps, volcanos, dotplots, `blend` and
  `embedding_density` got calmer, clearer colors.
- **Points that fit the data.** Embedding plots choose a point size from the number
  of cells, from a few hundred to a million. Tissue spots nearly touch at any figure
  size.
- **cytoplex `Atlas` support.** Plot data that does not fit in memory: only the
  columns a plot needs are read. Requires cytoplex 0.2.1 or later.

## Upgrade notes

- The dots of `dotplot` are filled now. Replace `+ scale_color_*()` with
  `+ scale_fill_*()` to recolor them.
- To bring back an old look, use the table of former values in `CHANGELOG.md`.
- ggrust 1.3 or later is required.

## Also fixed

- `heatmap` colored the group bars of numbered clusters in reverse order.
- `xyplot` colored numbers with a palette meant for categories.
- `volcano` accepts prefixed MuData columns, and a failed ranking no longer erases
  the stored one.

See `CHANGELOG.md` for details.
