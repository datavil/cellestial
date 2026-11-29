# Cellestial 1.0.1

A maintenance release that moves cellestial onto ggrust 1.x. No API changes.

## Dependencies

- ggrust is raised to 1.x (`ggrust>=1.0.0,<2.0`). Grids built with `gggrid` or
  `layout` now reject a member that is not a plot, a grid or `None` when the
  grid is built, with a `ValueError` naming the position (it used to raise an
  `AttributeError` only when the grid was rendered).

## Fixed

- Legend titles in the distribution plot themes are bold again (ggrust 1.x
  reads font faces case-sensitively).

See `CHANGELOG.md` for details.
