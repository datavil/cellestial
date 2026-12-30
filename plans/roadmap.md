# Roadmap: open issues

Order of work for the [open issues](https://github.com/datavil/cellestial/issues), as of
2026-12-30 (version 1.1.2). GitHub holds the details of each issue; this file holds only
the order, the decisions to make and what "done" means. Version numbers are proposals.

## Workflow for one issue

1. **Pick** the first unchecked issue below. If it has a **Decide** note, settle that
   with the user first.
2. **Reproduce** it on `dev`. If it no longer fails, comment on the issue and close it.
   If the cause is in ggrust or cytoplex, open an issue there and move it to Blocked.
3. **Test first:** turn the example of the issue into a failing test.
4. **Fix** it with the smallest change that passes. For a visual issue, render a PNG
   before and after, and look at both.
5. **Check:** bug-hunting sub agent, `ruff`, `ty`, full test suite.
6. **Record** it in `CHANGELOG.md` (with the issue number) and `plans/audit_AI.md`.
7. **Land:** commit with the issue number, merge into `dev`, push.
8. **Close** the issue with the commit hash, and check it off here.

One issue per branch. A milestone is released when all its boxes are checked. New issues
go into a milestone when they are opened: bugs in the next patch release, features in a
later minor one.

## 1. Small fixes (1.1.3)

- [ ] [#93](https://github.com/datavil/cellestial/issues/93) `volcano(group_by=...)`
  needs scanpy, which is not a dependency.
  **Decide:** a clear error only (recommended), or also a `cellestial[ranking]` extra.
  Done when: without scanpy, a cellestial error says to install it, compute the ranking
  first or pass a table of results.
- [ ] [#94](https://github.com/datavil/cellestial/issues/94) A third component cannot be
  mapped to `z`.
  **Decide:** count the components named in `mapping` (recommended), or let `xy` take three.
  Done when: `umap(xy=(1, 2), mapping=aes(z="X_UMAP3")) + coord_3d()` draws.
- [ ] [#95](https://github.com/datavil/cellestial/issues/95) `volcano` and `markers` do
  not recognise the `feature_id` column of cytoplex.
  Done when: such a table draws without `variable_column`, and a table with both columns
  still uses `name`.
- [ ] [#79](https://github.com/datavil/cellestial/issues/79) Dendrogram errors. Text
  columns and single groups are already handled on `dev`; boolean columns still fail
  with a misleading `DendrogramMismatchError`.
  Done when: a boolean `group_by` draws with `dendrogram=True`, and tests cover text,
  boolean and single-group columns.

## 2. Plots leave the data alone (1.2.0)

- [ ] [#85](https://github.com/datavil/cellestial/issues/85) `dendrogram=True` stores the
  clustering in the user's data. Changes behavior: needs a changelog note for anyone
  reading the stored result.
  Done when: `annotated_heatmap`, `dotplot`, `heatmap` and `stacked_violin` leave the
  data unchanged, and an existing stored dendrogram is still used.
- [ ] [#86](https://github.com/datavil/cellestial/issues/86) A `group_by` column named
  `position_y` collides with internal columns.
  Done when: columns named like any internal column (`position_*`, `*_center`,
  `*_extent`) draw correctly, or raise a clear error.
- [ ] [#89](https://github.com/datavil/cellestial/issues/89) ggrust layers need `x` and
  `y` repeated.
  **Decide:** whether to put `x` and `y` in the mapping of the plot too. It touches every
  plot, and the `+` layers of cellestial read the mapping of layer 0.
  Done when: `umap(...) + geom_density_2d()` and `violin(...) + geom_boxplot()` draw, and
  the existing `+` layers work as before.

## 3. Annotated heatmap (1.3.0)

- [ ] [#81](https://github.com/datavil/cellestial/issues/81) Group lines continue through
  the annotation tracks.
  Done when: they line up in both orientations and stay out of the dendrogram and titles.
- [ ] [#84](https://github.com/datavil/cellestial/issues/84) Cluster the genes.
  **Decide:** the parameter name (for example `key_dendrogram`), and whether clustering
  cells within groups is part of it.
  Done when: keys follow the tree and `variable_group_by` blocks stay together.
- [ ] [#80](https://github.com/datavil/cellestial/issues/80) Group titles overlap with
  many small groups.
  **Decide:** spread the names, or drop those that do not fit.
  Done when: 27 groups are readable at the default size without a dendrogram. The
  dendrogram case needs ggrust support: open an issue there.
- [ ] [#83](https://github.com/datavil/cellestial/issues/83) The bottom axis line runs past
  the transposed heatmap. First find out whether ggrust or a theme setting draws it.
  Done when: the line spans the heatmap only, or the issue has moved to ggrust.

## Blocked

- [ ] [#82](https://github.com/datavil/cellestial/issues/82) Semi-transparent
  `annotation_colors` look darker than their legend. Waits for side rasters in ggrust
  ([ggrust#7](https://github.com/datavil/ggrust/issues/7)).
  Meanwhile: say in the docstring that the colors should be opaque. This can go into any
  release.
