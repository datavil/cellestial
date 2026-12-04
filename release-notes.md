# Cellestial 1.0.2

A maintenance release with a heatmap layout fix. No API changes.

## Fixed

- `heatmap` with `dendrogram=True` draws the tree right against the last
  column. The x axis used to be padded on both sides, which left an empty strip
  between the heatmap and the dendrogram.

## Changed

- `stacked_violin` builds its violins faster on many groups and keys. Output
  is identical.

See `CHANGELOG.md` for details.
