# Cellestial 1.1.1

Group titles and a cleaner layout for `annotated_heatmap`, fixes for marker genes
the data lacks, and support for newer cytoplex versions.

## Highlights

- **Group titles.** `annotated_heatmap(group_titles=True)` names each group beside
  its block.
- **Cleaner annotated heatmaps.** Tracks have the same colors as their legends,
  track titles no longer run into each other, and legend titles sit above their
  keys.
- **Newer cytoplex versions.** Plots of an `Atlas` work with the coming
  cytoplex 0.4, which calls genes features. cytoplex 0.2.1 and later still work.

## Upgrade notes

- Legend titles are plain in every plot. To get bold ones back, add
  `theme(legend_title=element_text(face="bold"))`.
- Titled tracks of `annotated_heatmap` above or below the heatmap are thicker by
  default. Set `column_annotation_height` or `row_annotation_width` to change them.

## Also fixed

- `markers=True` in `heatmap`, `dotplot` and `stacked_violin` skips ranked genes the
  data does not hold, with a warning, instead of raising an error.
- `annotated_heatmap` draws tracks of only missing values in gray, and no longer
  leaves a gap below the tree or a stray axis beside group labels.
- The `markers` plot no longer warns about a missing font.

See `CHANGELOG.md` for details.
