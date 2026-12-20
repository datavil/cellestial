

## MEMORY

# Memory Index

- [Project: Cellestial architecture & design](project_cellestial_architecture.md) — Single-cell viz library built on Lets-Plot + AnnData; layered modular design, Polars-first, grammar of graphics
- [Project: Cellestial function inventory](project_cellestial_functions.md) — What every function does: frames, single plots, layers, util, themes
- [Project: Cellestial tooling](project_cellestial_tooling.md) — Uses Poetry (not uv/pip) for deps and running commands
- [Project: Cellestial code patterns](project_cellestial_patterns.md) — Naming conventions, parameter patterns, singular/plural pairs, type annotations, data transformation patterns
- [Feedback: Test code changes](feedback_test_code.md) — Run actual test code (load data via cl.datasets.bone_marrow(cache_directory="data")) before reporting success

- [Feedback: Sync repo MEMORY.md](feedback_sync_repo_memory.md) — Mirror every auto-memory change in repo's `MEMORY.md` (index line + inlined source block)
- [Feedback: Avoid shortened variable names](feedback_naming.md) — No abbreviations like `grp_idx`/`obs`/`cfg`; use full words (only `n`-style counts OK)
- [Feedback: Docs avoid AnnData internals](feedback_docs_no_anndata_internals.md) — Don't reference AnnData slots OR scanpy APIs (`scanpy.tl.dendrogram`, `key_added`) in user-facing docstrings; abstract them
- [Feedback: Docstring backtick discipline](feedback_docstring_backticks.md) — Don't sprinkle double backticks; match neighboring params (single backticks for identifiers, plain text otherwise)
- [Feedback: Docstring single-line summary](feedback_docstring_single_line_summary.md) — One-line summary then Parameters; extra context goes into a Notes section, never floating prose
- [Feedback: Don't overengineer key resolvers](feedback_dont_overengineer_resolvers.md) — `use_key | None -> default` is a one-liner; no scanning, no candidate ranking, no shape helpers unless there's real ambiguity
- [Feedback: Report only findings](feedback_report_only_findings.md) — When asked for weaknesses/problems, list those only; no "Not weaknesses (for completeness)" filler
- [Feedback: Never use em dashes](feedback_no_em_dashes.md) — User hates em dashes; never write them in code, docs, comments, or chat
- [Feedback: `if isinstance(data, AnnData)` block stays](feedback_isinstance_anndata_block.md) — Never flatten to `if not isinstance: raise`; positive branch hosts AnnData-specific ops for future multi-backend support
- [Feedback: No AnnData language in plot bodies](feedback_no_adata_language_in_plots.md) — Plot functions and their error messages stay backend-agnostic; adata.uns/obs/etc. live in helpers under `if isinstance(data, AnnData):`
- [Feedback: No hidden aesthetic promotion](feedback_no_hidden_aesthetic_promotion.md) — Don't auto-promote `group_by` to `fill`/`color`; user wires aesthetics explicitly, prefer warn+facet over hidden magic
- [Project: Lets-plot scale_size shrinks geom_text](project_letsplot_scale_size_text_quirk.md) — `scale_size(range=...)` silently shrinks `geom_text(size=N)` constants ~5x; bypass with `size_unit="x"`/`"y"`. Key-group brackets avoid it since ggrust 0.7 (axis guide).
- [Feedback: Explicit list+extend over splat](feedback_explicit_list_extend.md) — Prefer `x = list(x); x.extend(...)` over `[*a, *b]` when merging a sequence param with computed items
- [Feedback: Record AI-written functions in audit_AI.md](feedback_audit_ai_tracking.md) — Any function an agent generates or significantly modifies gets a row in `plans/audit_AI.md`; leave verification columns blank for the user to fill
- [Project: Polars drop/exclude null gotcha](project_polars_drop_null_gotcha.md) — Exclude filters need `~col.is_in(values).fill_null(False)` or they silently drop null-category rows too
- [Project: Deferred layers read the built frame](project_deferred_layers_read_frame.md) — Don't narrow embeddings in plot functions; `cl.stream()` reads velocity embeddings from the frame after the plot call
- [Feedback: Track breaking changes in CHANGELOG.md](feedback_changelog_breaking_changes.md) — Record breaking API changes under a new `## [Unreleased]` in repo-root `CHANGELOG.md` (`### Breaking` + migration note); never edit a published dated section
- [Project: geom_raster aspect lock](project_letsplot_geom_raster_aspect.md) — lets-plot geom_raster forces square pixels; cl.heatmap rescales y, cl.annotated_heatmap (cellestial/complex) uses geom_tile + gggrid(align, guides)
- [Project: ggrust facets and thin rects](project_ggrust_facets_and_thin_rects.md) — Facets drop ggside layers; dense geom_rect outlines hide fill (size=0); ribbons need per-track-per-group `group`
- [Project: annotated_heatmap overflow](project_annotated_heatmap_overflow.md) — cl.annotated_heatmap layout: dendrogram clip fixed (expand left margin), legend overflow fixed (bottom horizontal compact, set on subplots+grid); per-track brewer palettes; bar-end labels tried+reverted (leftmost row-label column clips). ggsize is not a fix.
- [Project: Distribution aesthetic param naming](project_distribution_aesthetic_naming.md) — Keep `color`/`fill` as column mappings and `geom_color`/`geom_fill` as constants; never rename to `color_by`/`fill_by` (collides with live lets-plot passthrough)
- [Project: MuData container](project_mudata_container.md) — MuData support routes through internal `_Container`/`_MuDataContainer`; dtype doubling, obsmap alignment, obsm masks, non-raising lookup, lazy import
- [Project: Math audit open findings](project_math_audit_open_findings.md) — 2026-08-05 audit of volcano/bracket/KDE/spatial math; 4 defects fixed, 6 open items listed
- [Feedback: Refactors preserve behavior](feedback_refactor_preserves_behavior.md) — Helper extraction/refactor must keep behavior identical (rows, dtypes, messages); behavior changes only for bugs, proposed separately
- [Project: ggrust tile width is relative](project_ggrust_tile_width_relative.md) — geom_tile width/height are fractions of data resolution, not data units; omit them for touching tiles
- [Project: bone_marrow dataset (was pbmc3k)](project_pbmc3k_labels.md): Bundled dataset is bone marrow; loader renamed pbmc3k -> bone_marrow (no alias), labels fixed with the scanpy tutorial mapping
- [Project: build_frame categoricals are pl.Enum](project_build_frame_enum.md) — Source category order via pl.Enum; accept Enum in dtype checks, cast to String before string compares/joins
- [Feedback: Quick plots keep default fill](feedback_quick_plots_keep_default_fill.md) — `highest_expressed_genes` keeps per-gene fill; no-promotion rule not applied to convenience plots
- [Project: Layer 0 carries the mapping](project_layer_zero_mapping.md) — Deferred `+` layers read aesthetics from layer 0; underlays (e.g. `outline=True`) must carry the main mapping with constants overriding
- [Project: Atlas container](project_atlas_container.md) — cytoplex Atlas goes through `_AtlasContainer`; one `select` per frame, rankings and dendrograms are computed on request, unique string columns slow every read
- [Feedback: cytoplex problems become issues](feedback_cytoplex_issues.md) — Open an issue at datavil/cytoplex (confirmed on main), never a workaround in cellestial
- [Project: ggrust mirrors images on a reversed axis](project_ggrust_image_reversed_axis.md) — `geom_imshow` + `scale_y_reverse` draws upside down; spatial passes a flipped `extent`
- [Project: Default colors by position](project_default_colors_by_position.md) — Category colors depend on position only; no count-based palette switch, filtered groups keep their color
- [Feedback: Plain legend titles](feedback_plain_legend_titles.md) — Legend titles are plain in every plot, never bold


---

## Source: project_deferred_layers_read_frame.md

---
name: project-deferred-layers-read-frame
description: Don't narrow embeddings (obsm/dimension_keys) in plot functions; deferred layers like cl.stream() read extra embedding columns from the built frame
type: project
---
Plot functions must NOT narrow which embeddings get materialised into the frame (i.e. do not pass `dimension_keys` to `build_frame` in `dimensional`, `umap`, etc.). Embeddings stay governed by `include_dimensions`.

**Why:** Deferred layers added after the plot call (notably `cl.stream()`, the velocity layer in `cellestial/layers/stream.py`) read columns from the *already-built* frame via `retrieve(plot)`. `cl.stream()` needs a *different* embedding than the plotted one — e.g. plotting `X_umap` but reading `velocity_umap` -> `VELOCITY_UMAP1/2`. Since `cl.stream()` lets users name velocity columns arbitrarily (`velocity_key=` / `velocity_prefix=`), the plot call cannot predict which embeddings a later layer will need. Narrowing `dimension_keys=[prefix]` caused `KeyError: Velocity columns not found`.

**How to apply:** When optimizing frame builds, narrow `metadata_columns` (unused obs/var columns) and skip the identifier column (`observation_id_column=None`) freely, but leave embeddings alone. Embeddings are cheap anyway (each capped at `max(xy)` columns). The other deferred layers (`arrow_axis`, `ondata_legend`, `cluster_outlines`, `bracket`) only read `x`/`y`/`color`, which are the plot's own aesthetics and always present, so `metadata_columns` narrowing is safe for them. See plans/frame_overhead_narrowing.md.

## Source: feedback_sync_repo_memory.md

---
name: Keep repo's MEMORY.md in sync with auto-memory
description: Whenever auto-memory is added/updated/removed, mirror the change in the repo's MEMORY.md at the project root (both the index line and the inlined source block)
type: feedback
---
Whenever you write, update, or delete a memory in the auto-memory directory (`~/.claude/projects/<project-slug>/memory/`), mirror the same change in the repo's `MEMORY.md` at the project root.

**Why:** The user maintains a checked-in `MEMORY.md` in the project root that aggregates the same memories alongside their inlined contents. The two should not drift; the repo file is the shareable / reviewable copy and goes to a public repo, so do not write absolute paths or usernames into it.

**How to apply:** The repo's `MEMORY.md` has two sections that both need updating in lockstep:
1. **Index lines** at the top — same format as auto-memory's `MEMORY.md`: `- [Title](file.md) — one-line hook`.
2. **Inlined source blocks** below, each under `## Source: <filename>.md` with the full frontmatter + body.

On every memory write/update/delete:
- Add/edit/remove the corresponding index line.
- Add/edit/remove the corresponding `## Source:` block (full content, not just a link).
Keep ordering consistent between the index and the source blocks.
Never include absolute home paths (e.g. `/Users/<name>/...`) in repo content; use `~` or relative descriptions.


---

## Source: feedback_docs_no_anndata_internals.md

---
name: Docs avoid AnnData-internal references
description: Don't reference AnnData/scanpy internals (uns['spatial'], obsm['X'], scanpy.tl.dendrogram, key_added) in user-facing docs and docstrings
type: feedback
originSessionId: 38fa3aa3-d285-4124-9b4f-be3c011e598b
---
Never name backend-specific structure or APIs in user-facing docstrings, Notes blocks, or error messages aimed at end users. This covers two categories:

1. **AnnData container slots:** `uns['spatial']`, `obsm['spatial']`, `obs['cluster']`, `var_names`, `layers['counts']`.
2. **Scanpy / other backend function names and parameter names:** `scanpy.tl.dendrogram`, `sc.tl.rank_genes_groups`, `key_added`, etc.

Use abstracted language instead: "image data", "spot coordinates", "the precomputed dendrogram", "the ranking", "the dataset".

**Why:** Cellestial aims to abstract over the data container (AnnData today, possibly others later — the architecture already accepts non-AnnData per `plans/TODO.md`). Surfacing AnnData or scanpy internals in docs leaks the implementation, dates the docs, and confuses users on alternative backends. Telling users "useful when `scanpy.tl.dendrogram` was run with custom `key_added`" assumes both the backend and the workflow.

**How to apply:** When documenting parameters, behavior, or notes, describe what the input *represents* (image, coordinates, gene expression, precomputed dendrogram) rather than where it lives or which library produced it. Internal code comments and private helpers referencing `uns/obsm/scanpy/etc.` are fine — this rule is for public docstrings and user-visible text only.


---

## Source: feedback_docstring_backticks.md

---
name: Docstring backtick discipline
description: Don't sprinkle RST-style double backticks in user-facing docstrings; use single backticks for python identifiers, plain text otherwise
type: feedback
---
Keep docstring formatting plain. Match the style of neighboring parameters in the same function — most existing cellestial docstrings use single backticks for python identifiers (`group_by`, `keys`, `aes()`) and plain text for everything else. Avoid wrapping prose phrases or default-value descriptions in double backticks reflexively.

**Why:** Reflexively reaching for RST-style double backticks (a habit borrowed from sphinx-heavy projects) clutters the rendered docstring with backtick noise and breaks tonal consistency with the rest of the file. The user flagged this directly: "you are using double backticks so freely." See `feedback_docs_no_anndata_internals.md` — the same review pass.

**How to apply:** Before submitting a docstring change, glance at the surrounding params. If they use plain prose with occasional single-backtick identifiers, match that. Reserve double backticks for true code-block-like literals where single backticks would be ambiguous, and even then prefer the shorter form when the rest of the docstring uses it.


---

## Source: feedback_docstring_single_line_summary.md

---
name: docstring-single-line-summary
description: Cellestial docstrings must have a single-line summary then go directly to Parameters; any extra context goes into a Notes section
type: feedback
---

Cellestial function docstrings should consist of exactly one summary line followed directly by the Parameters section. Do not add a paragraph below the summary line. If the function needs additional explanation that provides important context, place it under a `Notes` section (NumPy docstring style), not floating between the summary and Parameters.

**Why:** The user wants consistent, scannable docstrings. Free-floating prose between the summary and Parameters block clutters the rendered API docs and breaks the NumPy convention used in cellestial. Important context is fine, but it belongs in `Notes` where it's properly labeled.

**How to apply:** When writing or editing any cellestial docstring:
- Keep the first line a single concise summary sentence.
- Go straight to `Parameters` after a blank line.
- If there is meaningful context (caveats, behavior notes, references to related plots/keys), put it in a `Notes` section after `Returns`/`Examples`.
- Pair with `feedback_docstring_backticks.md` (reserve double backticks for true literals) and `feedback_docs_no_anndata_internals.md` (don't leak AnnData/scanpy internals).


---

## Source: feedback_dont_overengineer_resolvers.md

---
name: Don't overengineer key resolvers
description: For "use_key | None -> default" parameters, just do `key if key is not None else default` — no fuzzy matching, scanning, candidate ranking, or shape-detection helpers
type: feedback
---
When adding a "specify a key, default to something" parameter, the body should be one line: `key = use_key if use_key is not None else default_key`. Don't build resolvers that scan the container for similarly-named candidates, validate the value's stored shape, rank candidates by length, or warn about alternatives. Don't add structural-check helpers (`_looks_like_X`) or field-extractors (`_stored_Y`) as scaffolding. If the named key doesn't exist, fall through to whatever fallback the existing code had (recompute, raise, etc.).

**Why:** The user explicitly called this out: *"if dendrogram_key is None just use the default else use what is given. do not overcomplicate it."* The fancy resolver I built (`_resolve_dendrogram_key` with prefix/groupby matching, tiebreak rules, multi-candidate warnings, helper functions for shape detection and field unwrapping) was ~70 lines plus 9 tests for what should be 1 line plus 0 extra tests. The earlier `_resolve_embedding_key` (the user's own commit) IS more elaborate, but only because embedding lookups have a real ambiguity (multiple obsm keys with shared prefix, dimensionality varies). Dendrogram lookup has no such ambiguity — there's exactly one key the user named, or the canonical default. Don't generalize from one resolver's complexity to all resolvers.

**How to apply:** When introducing a `foo_key: str | None = None` parameter, first ask "is there genuine ambiguity to resolve, or just a default?" If it's just a default, write the one-liner. Only build a resolver when the search space actually has multiple plausibly-correct candidates and the user benefits from automatic disambiguation. See `feedback_docstring_backticks.md` and `feedback_docs_no_anndata_internals.md` for adjacent docstring lessons from the same review pass.


---

## Source: feedback_report_only_findings.md

---
name: Report only findings, no "for completeness" filler
description: When asked for weaknesses/problems/issues, list those only — don't pad with "things I checked but were fine"
type: feedback
---
When the user asks to scan for weaknesses, bugs, or problems, the report contains only what was found. Do not add a "Not weaknesses (worth noting for completeness)" / "Things I checked that look OK" / "Out of scope" section. Do not list code paths you inspected and cleared.

**Why:** The user called this out directly: *"why did you tell me this, what is the problem??"* — pointing at a section I'd labeled "Not weaknesses (worth noting for completeness)" in a weakness scan. Padding a findings report with non-findings:
- Inflates the report with content the user didn't ask for.
- Forces them to re-read and dismiss each item to confirm it's not a problem.
- Reads as self-congratulatory ("look at everything I checked"), not service.
- Dilutes the signal of the real findings.

**How to apply:** If asked "find X", return only the X you found. If something looked suspicious but turned out fine, drop it from the report. The exception is when *not finding* something is the answer itself ("no issues found in <area>") — that's a finding, not filler.


---

## Source: feedback_isinstance_anndata_block.md

---
name: Keep AnnData operations under `if isinstance(data, AnnData):` blocks
description: Never flatten the `if isinstance(data, AnnData):` block into an early-return type check; the block hosts AnnData-specific logic for future multi-backend support
type: feedback
originSessionId: 38fa3aa3-d285-4124-9b4f-be3c011e598b
---
When code uses `if isinstance(data, AnnData):` followed by AnnData-specific operations, **never** rewrite it into the early-return form `if not isinstance(data, AnnData): raise TypeError(...)`. Keep the positive-branch block.

**Why:** The library is designed to support more data containers in the future (per `plans/TODO.md` "ACCEPT possibly different objects other than AnnData"). The `if isinstance(data, AnnData): ...` shape exists so a future `elif isinstance(data, OtherType): ...` branch can be added without restructuring. Flattening it to a guard erases that hook and forces a refactor when a new backend lands.

**How to apply:** Anywhere a function dispatches on data type, structure as:

```python
if isinstance(data, AnnData):
    # AnnData-specific operations
    ...
else:
    msg = f"Unsupported data type: `{type(data)}`"
    raise TypeError(msg)
```

The trailing `else` raises on unknown types but the positive branch stays available for extension. Do NOT collapse to `if not isinstance: raise` even when it looks tidier; the user has explicitly chosen the verbose form for extensibility.


---

## Source: feedback_naming.md

---
name: Avoid shortened variable names
description: User dislikes abbreviated/shortened variable names in cellestial code; prefer full words
type: feedback
originSessionId: e066ee95-b168-470f-88b2-cdfc6623abda
---
Do not use shortened/abbreviated variable names (e.g. `grp_idx`, `obs`, `cfg`). Use full descriptive names like `group_index`, `group_indices`, `group_positions`.

**Why:** User explicitly stated they do not use shortened names unless the abbreviation is extremely obvious (like `n` for count). Readability over brevity.

**How to apply:** When writing or reviewing code in the cellestial project, expand abbreviated identifiers to full words. Only `n`-style single-letter counts are acceptable shorthand. Applies to local variables, parameters, and column names.


---

## Source: feedback_no_em_dashes.md

---
name: Never use em dashes
description: User strongly dislikes em dashes; never write them in code, docs, comments, or chat
type: feedback
originSessionId: 38fa3aa3-d285-4124-9b4f-be3c011e598b
---
Never use em dashes (—). User explicitly said "I hate them".

**Why:** Personal stylistic preference, stated directly.

**How to apply:** Applies everywhere: chat replies, docstrings, comments, commit messages, plan docs. Restructure the sentence instead. Use a period, comma, semicolon, parentheses, or colon. En dashes (–) and hyphens (-) are fine.


---

## Source: feedback_no_hidden_aesthetic_promotion.md

---
name: No hidden aesthetic promotion in plot APIs
description: Don't auto-promote one aesthetic (e.g. group_by) to another (e.g. fill) inside cellestial plot functions; the user wires aesthetics explicitly.
type: feedback
originSessionId: 663f107b-1049-48c8-9838-82cc5f88f988
---
When fixing or designing plot function APIs in cellestial, do not auto-promote a parameter like `group_by` to a different aesthetic slot (e.g. `fill`/`color`) when the situation would otherwise be ambiguous (multi-key + explicit `group_by`, etc.).

**Why:** The user designed `distribution.py` (and similar) to keep aesthetic mapping explicit on purpose. Auto-promoting `group_by` to `fill` for multi-key calls (the seaborn `hue=` style) is hidden behavior the user deliberately avoided. They prefer that the user wires `fill=`/`color=` themselves so the plot's aesthetics match exactly what was written.

**How to apply:**
- When the chosen `group_by` cannot be honored on the x-axis (e.g. multi-key forces `variable` onto x), warn and discard rather than silently re-routing it to `fill`/`color`.
- For multi-axis layouts (multi-key + explicit grouping), prefer faceted/grid variants (`violins`, `boxplots`, `volcanos`, etc.) over auto-dodging in the single-plot function.
- This applies to the whole plot family: `violin`/`boxplot`/`ridge`/`dotplot`/etc. — don't introduce hue-style auto-magic.


---

## Source: feedback_test_code.md

---
name: Test code changes before reporting success
description: User expects me to run the actual test code to verify changes work, not just syntax-check
type: feedback
---

Test code changes by running them against the actual dataset before reporting success.

**Why:** User called out that I should have tested the code myself instead of just checking syntax. Load the test data with `cl.datasets.bone_marrow(cache_directory="data")`.

**How to apply:** After implementing changes to plot functions, run the user's example code (or a minimal equivalent) via Bash to confirm it executes without error. Don't rely on syntax checks or linting alone.


---

## Source: feedback_no_adata_language_in_plots.md

---
name: No AnnData-specific language in main plotting functions
description: Plotting function bodies and error messages must stay backend-agnostic; AnnData-specific language (adata.uns, obs, obsm, etc.) belongs in helpers under `if isinstance(data, AnnData):`
type: feedback
originSessionId: 4a073345-7f3f-4538-b5fe-681d8d0358a1
---
Main plotting functions (heatmap, dotplot, etc.) must not reference AnnData internals (`adata.uns`, `adata.obs`, `adata.obsm`, `adata.X`, etc.) in code paths, error messages, or warnings.

**Why:** The library is designed to support multiple backends. Plotting functions describe what the user sees; AnnData-specific extraction belongs in helpers that get dispatched from inside `if isinstance(data, AnnData):` blocks. Leaking AnnData language into the plotting layer entangles the public API with one backend.

**How to apply:**
- Put AnnData reads (and the error messages that mention them) inside helpers (e.g. `_rank_genes_groups.py`).
- In the plotting function, wrap calls to those helpers in `if isinstance(data, AnnData):` so future backends can dispatch differently.
- Error messages in the plotting function should reference user-facing parameter names (`keys`, `group_by`, `markers`), not backend internals.


---

## Source: project_letsplot_scale_size_text_quirk.md

---
name: Lets-plot scale_size silently shrinks geom_text constants
description: When a plot has scale_size with an explicit range, geom_text(size=...) constants get re-routed through the size scale and render tiny (~5x smaller). Use size_unit="x" or "y" to bypass.
type: project
originSessionId: f7c1e22b-92de-4d63-a280-da2817eac2f7
---
When a lets-plot plot includes `scale_size(range=[a, b])` (range explicitly set),
ANY `geom_text(size=N)` constant in that plot gets re-mapped through the size
scale and renders much smaller than expected (empirically ~5-6x shrinkage with
typical dotplot ranges). `scale_size` with only `trans=` or `breaks=` does NOT
have this effect; `scale_size_continuous`, `scale_size_area`, `scale_size_identity`
are untested but suspected to behave similarly when `range` is set.

**Why:** lets-plot treats the size aesthetic as plot-global, even when `geom_text`
passes `size` as a constant rather than via `aes(size=...)`. The size scale's
output range applies to all size values, including text constants.

**How to apply:** Whenever a layer adds rotated/scaled text on top of a dotplot
(or any plot with `scale_size(range=...)`), pass `size_unit="x"` or `size_unit="y"`
to `geom_text`. That makes the text size be in axis units and bypasses the
scale_size routing. Calibrate the size value differently:
- Without size_unit: size is in lets-plot text units (~pt-like, e.g. 4-6 typical).
- With size_unit="y": size is in y-axis units (e.g. 0.2 means cap height = 0.2 y).

Key-group brackets no longer draw `geom_text`: they are an axis guide
(`guide_axis_nested(side="opposite")` via `_key_groups_guide` in
`cellestial/single/heatmap/utilities.py`), so the padding and label-size
calibration that this quirk forced is gone. The quirk still applies to any
other `geom_text` added to a plot with `scale_size(range=...)` (tracksplot's
hand-drawn brackets, for one).

**To reproduce / verify:** Build a plot with `geom_point(aes(size="value"))` +
`scale_size(range=[3, 30])` + `geom_text(size=8.6)`. The text renders at ~1px.
Add `size_unit="y"` to geom_text and the text renders at proper visual size.


---

## Source: project_cellestial_architecture.md

---
name: Cellestial architecture & design philosophy
description: Overview of cellestial's architecture, design philosophy, and how layers/plots/API fit together
type: project
---

Cellestial is a **single-cell visualization library** built on **Lets-Plot** and **AnnData**, designed for bioinformatics workflows.

**Why:** Purpose-built to give single-cell bioinformaticians a clean, composable plotting API that understands AnnData structure natively.

**How to apply:** New features should follow the layered, composable grammar-of-graphics model; plots are Lets-Plot `PlotSpec` objects that support `+` operator chaining.

## Architecture layers

1. **Base Layer** — `frames/` — AnnData → Polars DataFrame construction
2. **API Layer** — `single/` — Plot-generation functions by type
3. **Enhancement Layer** — `layers/` and `themes/` — additive plot layers and theme specs
4. **Utility Layer** — `util/` — helpers for operations on plots and data

## Data flow

```
User call (e.g., cl.umap(...))
  → Validation & preprocessing
      (axis inference, mapping merge, tooltip prep)
  → build_frame() → Polars DataFrame
  → ggplot() + geom_X() + scale + theme + optional interactive
  → Optional layers: arrow_axis / stream / cluster_outlines
  → Optional grid wrapper: gggrid() → SupPlotsSpec
```

## Module structure

```
cellestial/
├── __init__.py          # Public API exports (flat namespace)
├── _version.py
├── frames/              # build_frame: AnnData → Polars DF
├── single/
│   ├── base/            # plot() — bare ggplot wrapper
│   ├── basic/           # scatter, bar, heatmap
│   ├── common/          # xyplot, xyplots
│   ├── core/            # violin/boxplot, dimensional reduction
│   ├── special/         # dotplot
│   └── quick/           # (quick plotting utilities)
├── layers/              # arrow_axis, stream, cluster_outlines
├── themes/              # _THEME_DIMENSION, _THEME_SCATTER, etc.
└── util/                # get_mapping, retrieve, slice, colors, errors
```

## Core design philosophy (from philosophy.md)

Borrowed from ggplot, Zen of Python, and Rust.

1. **Modularity over abstraction** — Don't add params (e.g., `width`, `height`) for things the user can do themselves with `+ ggsize(800, 600)`. Accepting fewer params eliminates complexity and the risk of conflicting arguments. Especially valuable in notebooks/EDA.

2. **Predictability over flexibility** — Strict return types. `cl.umap(key: str) → PlotSpec` always. `cl.umaps(keys: Sequence[str]) → SupPlotsSpec` always. Never accept both a single key and a sequence in the same function to avoid inconsistent return types. Exception: `violin(keys: Sequence[str])` still returns `PlotSpec` (merges multiple geoms on one plot); `violins()` returns `SupPlotsSpec`.

3. **Explicitness over implicity** — Full names always: `violin()` not `vln()`, `include_dimensions=` not `inc_dims=`. Users must not need to remember the programmer's abbreviation choices.

4. **Simplicity & expressiveness** — No `plot` suffix in function names (`umap` not `umap_plot`), no sub-namespaces. The API is flat and self-evident.

## Additional design principles

- **Composability**: plots and layers combine with `+` (Lets-Plot)
- **AnnData-aware**: native understanding of obs, var, obsm, varm structure
- **Polars-first**: all DataFrame operations use Polars (not pandas)
- **Pre-configured themes**: one theme constant per plot family ensures visual consistency
- **Flat public API**: everything re-exported from `cellestial/__init__.py`


---

## Source: project_cellestial_functions.md

---
name: Cellestial function inventory
description: What every function in cellestial does — frames, single plots, layers, util, themes
type: project
---

## frames/build.py

- `build_frame(data, axis, variable_keys, include_dimensions)` — Main orchestrator: AnnData → Polars DataFrame
- `anndata_observations_frame()` — Extracts axis=0 (cells/observations)
- `anndata_variables_frame()` — Extracts axis=1 (genes/variables)
- Handles: categorical integer conversion, dimension inclusion (coords from .obsm/.varm), variable key lookup

## single/base/base.py

- `plot(data, mapping, axis, variable_keys, include_dimensions)` — Bare ggplot() wrapper; builds frame, no geom added

## single/basic/

- `scatter()` — geom_point(); optional `interactive=True` adds ggtb()
- `bar()` — geom_bar() for categorical/count data
- `heatmap()` — geom_tile() for 2D matrices, applies _THEME_HEATMAP

## single/common/

- `xyplot(data, x, y, mapping, tooltips, ...)` — Scatter with explicit x/y; auto tooltip generation; applies _THEME_SCATTER
- `xyplots(data, x, y, ...)` — Grid of xyplots; x/y broadcasting (single val replicated to match lengths); returns SupPlotsSpec

## single/core/distribution.py + distributions.py

- `_distribution(geom, data, key, ...)` — Core impl: unpivots data to long format, supports point overlays (jitter/point/sina), threshold filtering, position_jitterdodge
- `violin()` — Calls _distribution(geom="violin")
- `boxplot()` — Calls _distribution(geom="boxplot")
- `violins(data, keys, ...)` — Grid: one violin per key; share_ticks/share_axis remove redundant labels
- `boxplots(data, keys, ...)` — Grid: one boxplot per key

## single/core/dimensional.py + subdimensional.py + subdimensionals.py

- `dimensional(data, key, dimensions, xy, ...)` — Core dim-reduction plot; handles categorical (bright dusk) vs continuous (gradient) color; axis_type: None/axis/arrow; legend_ondata at centroids
- `umap()`, `tsne()`, `pca()` — Wrappers calling dimensional() with preset dimensions param
- `expression(key)` — Like umap but validates key is a gene; defaults axis_type="arrow"
- `dimensionals(data, keys, ...)` — Grid: one dimensional plot per key
- `umaps()`, `tsnes()`, `pcas()` — Wrappers for dimensionals()
- `expressions(data, keys, ...)` — Grid of expression plots

## single/special/dotplot.py

- `dotplot(data, keys, group_by, ...)` — Marker expression across groups; data ops: unpivot → groupby → mean expression + % expressing; size ∝ percentage, color ∝ mean expression; sort_by support

## layers/

- `arrow_axis(plot, size, length, angle, color, ...)` — Replaces standard axes with custom arrows; extracts data/mapping from existing plot
- `_modify_axis()` — Internal: removes std axis elements, draws geom_segment arrows at data min/max
- `stream(plot, velocity_prefix, ...)` — Velocity field visualization; requires scvelo; computes streamlines on grid; returns FeatureSpecArray
- `cluster_outlines(plot, groups, padding, level, grid_size, ...)` — KDE + contour extraction (scipy + skimage) → geom_path outlines around clusters

## themes/

- `_THEME_DIMENSION` — 500x400, Arial, Set2 colors
- `_THEME_SCATTER` — classic + Set2 brewer
- `_THEME_DIST` — classic, for violin/boxplot
- `_THEME_DOTPLOT` — classic + border, custom axis text
- `_THEME_HEATMAP` — blank grid, custom text

## util/

- `get_mapping(plot, index=0)` — Extracts combined mapping as dict from a plot
- `retrieve(plot, index=0)` — Extracts underlying DataFrame from a plot
- `slice(grid, index)` — Slices SupPlotsSpec by index/indices (exported as `slice`)
- `_determine_axis(data, keys)` — Infers axis 0 vs 1 by key location
- `_is_variable_key()` / `_is_observation_key()` — Type checking helpers
- `_select_variable_keys(data, keys)` — Filters to only gene names
- `_color_gradient()` — 2-color or 3-color continuous scale; midpoint: "mean"/"median"/"mid"/numeric
- `_legend_ondata(frame, x, y, group_by, ...)` — geom_text labels at cluster centroids
- `show_colors()` — Displays the predefined color palette grid
- Color constants: TEAL, BLUE, RED, CHERRY, LIGHT_GRAY, SNOW, PURPLE, PINK, ORANGE
- Custom exceptions: ConflictingKeysError, KeyNotFoundError, ConfilictingLengthError

## complex/annotated_heatmap.py

- `annotated_heatmap(data, keys, group_by=None, column_annotations, row_annotations, annotation_colors, scale_axis, max_rows=1000, ...)` — gggrid composite (returns SupPlotsSpec). Rows=cells (optionally grouped by `group_by`), cols=`keys`; var-metadata tracks on top, obs-metadata tracks on LEFT. Numeric track->gradient, categorical->discrete; `annotation_colors[name]` overrides per track (dict=manual, list=gradient/palette). `max_rows` bins contiguous rows (mean numeric / mode categorical). Uses geom_tile (see [[project_letsplot_geom_raster_aspect]]). No `observation_id_column` param (row id is `position_y`). Also supports `dendrogram` (clusters groups via `_get_dendrogram`, reorders, draws a left panel), plus heatmap passthroughs `mapping`, `group_lines_kwargs`, `dendrogram_color/size/key/kwargs`, `interactive` (ggtb), `**geom_kwargs`. Excludes `group_bars*`/`aggregate`/`key_labels*`/`geom`/`markers` (contradict the composite). All vertical panels share explicit y-limits so dendrogram leaves align with group blocks.
- `_order_observations(frame, group_by, group_order=None)` — sorts rows into contiguous group blocks (explicit group_order e.g. from dendrogram, else first-appearance; group_by=None -> unchanged); returns (frame, group_order|None)
- `_bin_observations(frame, group_by, max_rows)` — caps rows; reuses heatmap's `_bin_within_groups` proportional per-group allocation formula (not shared code); numeric->mean, categorical->mode
- `_assign_position_y(frame)` — adds `position_y`, first row at top
- `_annotation_scale(series, colors)` — resolves a track's fill scale
- `_annotation_strip(frame, position, value, horizontal, legend, colors, position_limits)` — one-row/col track plot
- group dendrogram: `scale_x_dendro`/`scale_y_dendro(leaf_levels=...)` on the observation axis, each leaf spanning its group's rows
- `_blank_strip_theme(legend)` — void theme shared by tracks + dendrogram
- `_as_list(keys)` — str|Sequence|None -> list


---

## Source: project_cellestial_patterns.md

---
name: Cellestial code patterns and conventions
description: Naming conventions, parameter patterns, type annotations, singular/plural pairs, data transformation idioms
type: project
originSessionId: 60712229-021e-44be-be24-48d71e77fc8b
---
## Singular vs. plural function pairs

Every plot type has a singular (single PlotSpec) and plural (SupPlotsSpec grid) version:

| Singular | Plural | Notes |
|----------|--------|-------|
| violin | violins | keys: Sequence[str] |
| boxplot | boxplots | |
| dimensional | dimensionals | |
| umap | umaps | wraps dimensional |
| tsne | tsnes | |
| pca | pcas | |
| expression | expressions | genes only, axis_type="arrow" default |
| xyplot | xyplots | x/y broadcasting |

No plural versions for: scatter, bar, heatmap, dotplot, plot

## Parameter patterns

### Key/keys
```python
# Single: optional key
dimensional(data, key=None, ...)
# Plural: required Sequence
dimensionals(data, keys: Sequence[str], ...)
```

### Axis inference
- Usually automatic via `_determine_axis()` — checks if keys in var_names (axis=1) or obs.columns (axis=0)
- Explicit: `axis: Literal[0, 1]`

### Mapping merge pattern
```python
_mapping = aes(x=x, y=y)
merged = _mapping.as_dict() | mapping.as_dict()  # user mapping wins
```

### Tooltip parameter
```python
tooltips: Literal["none"] | Sequence[str] | FeatureSpec | None
# None    → auto-generate from mapped keys
# "none"  → disable tooltips
# Sequence[str] → wrap in layer_tooltips()
# FeatureSpec   → use as-is
```

### Interactive parameter
```python
interactive: bool = False
# True → adds ggtb(size_zoomin=-1) for zoom
```

### Color/fill parameters
- Geom level: `geom_fill`, `geom_color`, `point_color`
- Scale level: `color_low`, `color_mid`, `color_high`, `midpoint`
- Discrete: `_categorical_scale(series, aesthetic)`: `_BRIGHT_DUSK` (30 colors, order matters: first 8 are color-blind safe), evenly spaced hues above 30 categories
- Continuous: `_color_gradient()` for expression/numeric data

### Default naming parameters
```python
observation_id_column: str = "Barcode"   # cell identifier column
variable_id_column: str = "Variable"      # gene identifier column
```

## Type annotation style
- Uses Python 3.10+ union syntax: `str | Sequence[str]`
- `TYPE_CHECKING` block for Lets-Plot type imports (avoid runtime circular)
- Literal types for constrained params: `Literal["umap", "pca", "tsne"]`
- Polars types used directly: `DataFrame`, `Series`

## Data transformation idioms (Polars)
- `.unpivot()` — wide → long format for multi-key distribution plots
- `.group_by().agg()` — aggregation for dotplot stats (mean expr, pct expressing)
- `.filter()`, `.with_columns()`, `.cast()` — standard transforms
- `.drop_nulls()` — clean after unpivot
- Categorical integer conversion in `build_frame()` — important for proper Polars typing

## Grid axes in plural functions
- `share_axis` / `share_ticks` -> `gggrid(axes="collect")`, `share_labels` ->
  `gggrid(axis_titles="collect")` (ggrust 0.7, patchwork rules: only identical
  neighbouring axes collapse; titles one per run). The per-plot `_share_*`
  helpers were removed.

## Color logic
- **Categorical key** → `_categorical_scale(...)` (bright dusk; numbers run grey through the dusk blues)
- **Continuous key** → `_color_gradient(low, mid, high, midpoint)`
  - 2-color: `scale_color_continuous(low, high)`
  - 3-color: `scale_color_gradient2(low, mid, high, midpoint)`

## Plot construction pattern
```python
plot = ggplot(frame, mapping) + geom_X(...) + scale + theme
if interactive:
    plot += ggtb(size_zoomin=-1)
# Optional layers added by user afterward with +
```

## Layer addition (deferred layer pattern)
- Layers (`arrow_axis`, `bracket`, `cluster_outlines`, `stream`) return a `DeferredLayer`
  (plain class with `__radd__` in `cellestial/layers/_deferred.py`) — they do **not** take
  `plot` positionally. The receiving plot is delivered by `__radd__` at `+` time.
- Primary usage: `umap + cl.arrow_axis()` (no `plot` arg needed).
- Advanced/escape-hatch: `ggplot() + cl.stream(plot=umap)` — the `plot` keyword-only
  argument lets callers pin an explicit data source when the receiving plot is
  different (e.g. drawing stream on an empty canvas beside the source).
- ggrust's `PlotSpec.__add__` returns `NotImplemented` for unknown operands, so
  `__radd__` runs. `DeferredLayer` must not subclass `FeatureSpec`/`PlotSpec`
  (the lets-plot era needed a `PlotSpec` subclass; dropped with ggrust 0.7).


---

## Source: project_cellestial_tooling.md

---
name: Cellestial uses Poetry
description: Package/dependency management for cellestial is Poetry, not uv or pip
type: project
originSessionId: 4a2f596c-0e94-46e7-8439-87c79a139128
---
Cellestial uses **Poetry** for dependency management and running commands.

**Why:** User explicitly confirmed on 2026-04-13 after I suggested `uv` commands.

**How to apply:** Use `poetry add`, `poetry add --group dev`, `poetry run <cmd>`, `poetry install` — not `uv`, `pip install`, or `pip install -e .`. When suggesting dev tool installation or test commands, default to Poetry syntax.


---

## Source: feedback_explicit_list_extend.md

---
name: feedback-explicit-list-extend
description: Prefer explicit `list(x); x.extend(...)` over unpacking `[*a, *b]` when combining a user-supplied sequence with extra items
type: feedback
---

When combining a user-supplied sequence (possibly None) with additional items, prefer the explicit two-line form:

```python
variable_keys = list(variable_keys)
variable_keys.extend(_select_variable_keys(data, keys))
```

Do NOT collapse into `variable_keys = [*(variable_keys or []), *_select_variable_keys(data, keys)]`.

**Why:** User finds the splat-unpacking form ugly. The explicit form reads top-to-bottom, mirrors patterns already used elsewhere in the codebase (see `cellestial/spatial/spatial.py` around the `variable_keys` handling), and the variable's role is clearer.

**How to apply:** Whenever you reach for `[*a, *b]` to merge a sequence parameter with computed items in this codebase, write `x = list(x); x.extend(...)` instead.


---

## Source: feedback_audit_ai_tracking.md

---
name: Record AI-written functions in audit_AI.md
description: Whenever an agent generates or significantly modifies a function, add a row for it to plans/audit_AI.md
metadata:
  type: feedback
---
Whenever an agent (Claude or any other model) writes a new function or modifies a significant portion of an existing one in cellestial, add a row for that function to `plans/audit_AI.md`.

**Why:** The user tracks every AI-touched function there so each can later be verified (behavioral, visual, edge cases, line-by-line review). Functions that get AI-written but never logged silently escape that review pass. The audit table replaced the old inline `# AI-GENERATED:` / `# AI-MODIFIED:` source comments (removed in commit "replace AI notice"), so the markdown table is now the single source of truth.

**How to apply:** The table columns are `Function | AI status | Source | Behavioral | Visual | Edge cases | Line-by-line`.
- `AI status`: `GENERATED` for brand-new functions, `MODIFIED` for significant edits to existing ones.
- `Source`: the model that did the work (e.g. `Claude 4.7`, `Claude 4.6`, `Mixed`).
- Leave the verification columns (`Behavioral`, `Visual`, `Edge cases`, `Line-by-line`) blank when adding the row; the user fills `✓` after they review. Do not mark them verified yourself unless you actually ran/verified that check.
Place the new row near related functions (e.g. singular/plural pairs and their helpers together). Key private helpers count too (the table already lists `_spatial_components`, `_get_dendrogram`, `_build_markers_frame`, etc.).


---

## Source: project_polars_drop_null_gotcha.md

---
name: project_polars_drop_null_gotcha
description: Polars exclude/drop filters must use `.fill_null(False)` or they silently drop null rows too
type: project
---

When implementing a `drop`/exclude filter on a categorical column in polars, use
`frame.filter(~pl.col(col).is_in(values).fill_null(False))`, NOT plain
`~pl.col(col).is_in(values)`.

`is_in` returns `null` (not `False`) for null entries, and `filter` drops null
rows. So `~col.is_in([...])` removes unannotated/`None`-category rows in addition
to the requested groups. `.fill_null(False)` keeps the null rows.

This is how the `drop` parameter is implemented across the plotting functions
(spatial, dimensional/_distribution/ridge). The positive `groups` keep-filter
does not need this since dropping nulls there is acceptable.

## Source: feedback_changelog_breaking_changes.md

---
name: feedback_changelog_breaking_changes
description: Record breaking API changes in CHANGELOG.md under the current poetry version
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 57b2d5d0-1108-4eee-846f-2d405d724e6e
  modified: 2026-08-06T12:06:37.778Z
---

When making a breaking API change (renaming/removing/repurposing a public
parameter or function), record it in the repo-root `CHANGELOG.md` under a
`### Breaking` heading, with a one-line migration note (e.g. "replace `old=` with
`new=`). Keep a Changelog style; non-breaking fixes go under `### Fixed`.

**Why:** The user tracks breaking changes by version so users can migrate; this
matters more as the project approaches v1.0.

**How to apply:** Add a new `## [Unreleased]` section at the top and write there.
Do not append to the topmost dated section just because it matches
`poetry version`: that version is usually already published, and editing it
rewrites shipped release notes (corrected on 2026-08-06, when entries went into
a published `## [0.60.0] - 2026-08-06`). `poetry version` matching a dated
section is evidence the release happened, not that it is pending. Only write
into a dated section when the user says that release is still open. The user
renames `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` at release time, where
`release.sh` reads `poetry version -s`. Related: [[feedback_audit_ai_tracking]].

## Source: project_letsplot_geom_raster_aspect.md

---
name: project_letsplot_geom_raster_aspect
description: lets-plot geom_raster locks square pixels (data aspect); heatmaps must dodge it
metadata:
  type: project
---

In lets-plot (4.10), `geom_raster` renders with square pixels: the panel aspect
is forced to the data dimensions (n_x : n_y). For a heatmap with few columns and
many rows this collapses to a thin line. Two ways the repo handles it:

- `cl.heatmap` (single ggplot): rescales per-cell `position_y` to span `[0, n_x-1]`
  (same range as x) in `_assign_positions` (`y_step = (n_x-1)/(n_y-1)`), so raster's
  square pixels yield a square-ish plot regardless of cell count.
- `cl.annotated_heatmap` (in `cellestial/complex`, a `gggrid` composite): now uses
  `geom_raster` + `coord_cartesian()`. `coord_cartesian()` FREES raster's forced
  square-pixel aspect (without it the few-column many-row heatmap collapses to a thin
  sliver, verified), so the grid widths/heights control the shape. This is a simpler
  dodge than `cl.heatmap`'s y-rescaling. Annotation strips still use `geom_tile`.

Composite alignment relies on `gggrid(align=True)` (aligns panel areas across the
grid despite differing axis labels) and `guides="collect"` (gathers each track's
legend). `aes()` objects do not combine with `+`; build one `aes(...)` per geom.
See [[project_cellestial_functions]] and [[project_annotated_heatmap_overflow]].

---

## Source: project_annotated_heatmap_overflow.md

---
name: project_annotated_heatmap_overflow
description: cl.annotated_heatmap layout fixes (dendrogram clip, legend overflow) and why bar-end track labels were reverted
metadata:
  type: project
---

`cl.annotated_heatmap` (`cellestial/complex/annotated_heatmap.py`, a `gggrid`
composite) layout notes:

- **Dendrogram clip (fixed)**: the root segment sat flush on the panel/canvas edge.
  Fixed by giving `_dendrogram_panel`'s `scale_x_continuous` a small left margin
  (`expand=[0.05, 0]`). ggsize does NOT fix this (it only rescales proportionally).
- **Legend overflow (fixed)**: collected legends stacked into one tall right-side
  column that clipped off the bottom. Fixed by moving them to one bottom row.
  KEY lets-plot 4.10 gotcha for `gggrid(guides="collect")`: the grid theme controls
  ONLY legend PLACEMENT/arrangement (`legend_position`, `legend_box`,
  `legend_direction`); legend ELEMENT properties (`legend_position` per subplot,
  `legend_key_size`, `legend_text`, `legend_title` sizes) must be set on the SUBPLOTS
  that own each legend, or they are ignored. So: subplots (heatmap +
  `_blank_strip_theme`) carry `legend_position="bottom"` + `_LEGEND_THEME`
  (key_size=10, text size 9, title size 10); the grid carries only
  `theme(legend_position="bottom", legend_box="horizontal", legend_direction="horizontal")`.
  Since the port to a single ggrust plot (checked on 1.3.0): legends that do not fit one
  row wrap into more rows by themselves, and `legend_title_position="top"` puts titles
  above the keys. `_LEGEND_THEME` uses it (2026-12-20), because titles beside the keys
  have no gap and touch the color bars.
- **Pale tracks (fixed 2026-12-20)**: ggrust smooths tile edges, so tiles that only
  touch blend with the white background; with ~1000 tiles the tracks turned paler than
  their legend. `_track_layers` lets each tile reach under the next ones
  (`width_unit="identity"`, rows sorted by position). Sorting changes the order in which
  categories first appear, hence their colors: text columns become a `pl.Enum` first.
  ggrust has no side-panel raster, which would be the cleaner fix.
- Each annotation track gets a distinct ColorBrewer palette cycled from
  `_BREWER_PALETTES` via `scale_fill_brewer` (categorical tracks only; numeric keep
  the gray gradient). Palette order is qualitative-first (Spectral, Accent, Dark2,
  Paired, Pastel1/2, Set1/2/3) then diverging. Strip x-axis lines removed via
  `axis_line=element_blank()`.
- **Legend titles are plain** since 2026-12-20, see [[feedback_plain_legend_titles]].
- **Transposed tree on top** (2026-12-20): `guide_axis_dendro(side="opposite")` with the
  x axis at the bottom and `axis_text_x` blank. ggrust keeps a line of text free for an
  x axis with `breaks=[]`, and reads `position="bottom"` on `scale_ysidex_discrete` as
  unset, so the names follow the main axis: a top axis would pull them under the tree.
- **Track titles**: size 9; titled x-band tracks default to 0.06 of the heatmap. Many
  titled tracks in a small plot still touch: use a larger `ggsize` or track width.
- **Group titles** (`group_titles=True`, 2026-12-20): labels of the observation axis, so
  ggrust reserves their room and puts the tree outside them. Crowded names overlap;
  `guide_axis_mark` spreads them but spills past an upright plot with many groups.
- **`layers` param**: `annotated_heatmap(..., layers=...)` adds extra lets-plot
  layers to the heatmap; accepts a single `FeatureSpec` OR a sequence of them. A
  `scale_fill_*` like `scale_fill_viridis()` overrides the default value gradient
  (added after it, last wins, no warning).
- **Heatmap geom is `geom_raster` + `coord_cartesian()`** (was `geom_tile`). Raster
  is fast for many cells; `coord_cartesian()` is required to free raster's square-
  pixel aspect lock (else the heatmap collapses to a sliver). See
  [[project_letsplot_geom_raster_aspect]].

**Bar-end track labels were tried and REVERTED.** The idea: dedicated label lanes
in the grid (top lane for row-track names rotated vertical, right lane for
column-track names). Column (horizontal) labels worked. The vertical row labels did
not: they live in the thin row-annotation columns (`row_annotation_width` ~0.025) and
the LEFTMOST row-label cell collapses to near-zero width and clips the text to
slivers, independent of `align` (False too) and of text length (swapping order moves
the clip to whichever name is leftmost). A real fix needs the labels decoupled from
the thin strip columns (e.g. one spanning label panel), not per-strip cells.

See [[project_letsplot_geom_raster_aspect]].

## Source: project_distribution_aesthetic_naming.md

---
name: project-distribution-aesthetic-naming
description: "Distribution plots keep `color`/`fill` as column mappings and `geom_color`/`geom_fill` as constants; never rename to `color_by`/`fill_by`"
metadata: 
  node_type: memory
  type: project
  originSessionId: 08760f2e-c436-434e-a22a-0e5b0acedbba
  modified: 2026-08-04T07:25:25.841Z
---

Decided 2026-08-04: cellestial's distribution plots (`violin`, `boxplot`, `histogram` and plurals) keep this parameter scheme, and it should not be renamed.

- bare aesthetic name (`color`, `fill`) = name of a column to map
- `<element>_<aesthetic>` (`geom_fill`, `geom_color`, `point_color`, `arrow_color`, `color_low`) = literal constant on a named layer
- `<thing>_by` (`group_by`) = column to operate by

**Why:** renaming the mappings to `color_by`/`fill_by` would collide with lets-plot's own `fill_by`/`color_by` layer parameters, which mean something completely different (which aesthetic channel the layer paints from: `'fill'`, `'color'`, `'paint_a'`, `'paint_b'`, `'paint_c'`). Those already work in cellestial today via `**geom_kwargs` passthrough, verified: `cl.violin(adata, "CD3E", color="leiden", fill_by="color")` emits `{'geom': 'violin', 'fill_by': 'color'}`. A rename would shadow a working feature. Separately, `color='leiden'` matches scanpy's convention, which is what the target audience already expects.

**How to apply:** leave the names alone. The real confusion (a ggplot user writing `fill="red"`) is handled by `_validate_aesthetic_columns` in `cellestial/util/utilities.py`, called from `_distribution`, which raises `KeyNotFoundError` pointing at `geom_fill=`. See [[project-cellestial-patterns]] and [[project-letsplot-fill-vs-fill-by]].

## Source: project_mudata_container.md

---
name: project-mudata-container
description: "MuData support runs through the internal _Container/_MuDataContainer in cellestial/frames/_container.py, plus the four non-obvious gotchas it exists to handle"
metadata: 
  node_type: memory
  type: project
  originSessionId: 41c50580-0061-4bc3-a70b-0782c4865902
  modified: 2026-08-04T13:00:50.598Z
---

MuData support (added 2026-08-04) routes every backend-specific access through
`cellestial/frames/_container.py`: `_Container` (works for AnnData, and for
MuData wherever the two duck-type alike) and `_MuDataContainer`, which overrides
only the methods that diverge. Build one with `_container(data)`. It is
internal: underscore module and names, absent from every `__all__`, never in a
public signature. `plans/mudata.md` is the design record.

**Why a class when principles.md says "no additional classes":** that rule is
about the user-facing API. `cellestial/layers/_deferred.py` already holds an
internal class. Confirmed with the user.

**Four things that look fine and are not:**

1. **Fill dtype.** `np.full(n_obs, np.nan, dtype=float)` is float64 while `.X`
   is float32 in nearly all single-cell data, so every fetched column doubles.
   Use `np.promote_types(values.dtype, np.float32)`, which keeps float32 and
   still widens int32/int64 (float32 cannot hold those exactly past 2**24).
2. **Observation alignment.** `obsmap[modality]` holds 1-based positions with 0
   meaning absent. It is dense in `minipbcite.h5mu`, so positional assignment
   passes every test on the real fixture and corrupts any object where a
   modality is missing cells. Test it synthetically.
3. **`obsm`/`varm` masks.** A container keys one boolean membership mask per
   modality alongside the real embeddings, so unfiltered they become junk
   `RNA1`/`PROT1` columns in every frame. `_without_modality_masks` drops them.
4. **Two lookups, not one.** `owns_variable` never raises (the `_is_*`/`_are_*`
   predicates run in boolean context); `resolve_variable` raises. Collapsing
   them makes `_is_variable_key(mdata, "rna:leiden")` raise instead of returning
   False, breaking classification of the pulled-up metadata columns.

**Prefix semantics differ by axis.** `modality:column` is mudata's own
convention for obs/var *columns* (`mdata.obs` already carries `rna:leiden`).
For var *names* it is ours: `mdata[:, "NKG7"]` works bare, `mdata[:, "rna:NKG7"]`
raises `KeyError`, and on a real collision mudata silently returns *both*
modalities with no warning. Hence `AmbiguousVariableError`.
`_Container.modality_column` strips the prefix when handing a container column
to a single modality (dendrograms).

**Circular import.** `cellestial/util/utilities.py` must import `_container`
lazily inside a function. `_container.py` imports `cellestial.util.errors`,
which executes `cellestial/util/__init__.py`, which imports `utilities` while
`_container` is still initialising.

See [[feedback_isinstance_anndata_block]], [[project_cellestial_architecture]],
[[project_polars_drop_null_gotcha]].

## Source: project_math_audit_open_findings.md

---
name: project-math-audit-open-findings
description: "Open findings from the 2026-08-05 audit of mathematical transformations (volcano, bracket, KDE, spatial); fixed items and what remains"
metadata: 
  node_type: memory
  type: project
  originSessionId: ff149c3a-3b9e-4b34-9a20-283ec90472fa
  modified: 2026-08-06T12:03:34.496Z
---

A full audit of every math-bearing plot and layer ran on 2026-08-05. Four defects
were fixed on 2026-08-06 (see `CHANGELOG.md` 0.60.0 and
`tests/test_audit_regressions.py`): volcano label ties, volcano adjusted-p naming,
`_range_inclusive`, and the `cl.stream()` arrow index.

Verified mathematically correct, no need to re-derive: `_correct_pvalues`
(matches statsmodels for bonferroni and fdr_bh including ties), star thresholds,
`stacked_violin` scale=area/count/width (matches ggplot2), the `cluster_outlines`
KDE grid orientation, dendrogram icoord/dcoord normalization and leaf interpolation,
`_highest_expressed_genes_frame`'s matvec identity, `_bin_within_groups`, and the
dotplot mean/percent-expressed aggregation.

Still open, reported to the user and not yet acted on:
- `bracket(test="ttest")` is Student's (`equal_var=True`); no way to request Welch
  because `**geom_kwargs` goes to the geom.
- Brackets test the plot's *filtered* frame, so `violin(threshold=0.1) + bracket()`
  silently tests only expressing cells. Undocumented.
- `p = 0` renders as `"p = 0"` under `prefix_style="="`.
- Volcano inherits scanpy's logFC pseudocount artifact: 88% of features called
  "down" on pbmc3k B Cells, most expressed in under 1% of cells. No expression prefilter.
- `_polygon_vertex_frame` concatenates interior rings onto the exterior, so a
  Polygon with a hole draws as one bogus path.

Resolved 2026-08-16: `scale_axis` was removed from `spatial`/`spatials` rather
than renamed to `scale: bool`. Standardization needs a shared colour scale across
several partitions to mean anything, which only the matrix plots have; a spatial
plot maps one value column onto one unbounded gradient that stretches to the data
range, so min-max scaling first was a visual no-op (verified: identical specs)
that only relabelled the colour bar and leaked normalized values into tooltips.
`dimensional` never had it, and scanpy puts `standard_scale` on heatmap/dotplot/
matrixplot/stacked_violin/tracksplot only, giving `sc.pl.spatial` vmin/vmax/
vcenter/norm instead. Old calls now fall into `**point_kwargs`, which lets-plot
ignores, so they render the same plot rather than erroring.

Related: [[project-cellestial-architecture]], [[feedback-changelog-breaking-changes]]

---

## Source: feedback_refactor_preserves_behavior.md

---
name: feedback-refactor-preserves-behavior
description: Refactors and helper extractions must not change function behavior unless fixing a bug; features/strictness go in separate, explicitly requested changes
metadata:
  type: feedback
---

A refactor (e.g. extracting duplicated blocks into a helper) must reproduce the old behavior exactly: same rows, same dtype handling, same warning and error text. Behavior changes are allowed only when they fix a bug.

**Why:** An agent extracted the four copied `groups`/`drop` filter blocks into `_filter_groups` and, in the same diff, added a `KeyNotFoundError` for unknown names, String/Enum/Boolean filtering via a cast, and moved ridge's filter before its threshold. The user found it neither clean nor surgical, and said: "functions do not change behavior unless there is a bug."

**How to apply:** When deduplicating, extract first and keep behavior identical, even keeping parameters that exist only to reproduce old messages. Check by comparing old and new side by side before reporting. Propose new behavior (stricter validation, wider dtype support) separately, and ask before doing it. Related: [[feedback-changelog-breaking-changes]], [[feedback-dont-overengineer-resolvers]].

## Source: project_ggrust_tile_width_relative.md

---
name: project-ggrust-tile-width-relative
description: ggrust geom_tile/geom_bar width and height are fractions of the data resolution, not data units; passing 1/(n-1) shrinks tiles to invisible
metadata:
  type: project
---

In ggrust (as in lets-plot), `geom_tile(width=..., height=...)` is a fraction of the data resolution (the smallest gap between positions), not a size in data units. For a 32x32 key on 0..1 levels, `width=1/31` made each tile 1/31 of its cell, so the tiles rendered as nothing. Leave width/height unset (default 1 = touching tiles).

**Why:** The `cl.blend` color key (issue #75, 2026-11-08) rendered empty until width/height were dropped.

**How to apply:** Omit tile width/height for touching tiles; use values below 1 only to add gaps. Related: [[project-letsplot-geom-raster-aspect]].

---

## Source: project_ggrust_facets_and_thin_rects.md

---
name: project-ggrust-facets-and-thin-rects
description: ggrust facets drop ggside layers; rect/ribbon outlines hide the fill of one-pixel-wide columns, so set size=0
metadata:
  type: project
---

Two ggrust 0.8 limits that shaped `cl.tracksplot` (issue #73, 2026-11-08):
- `facet_grid`/`facet_wrap` plots draw no side panels: `geom_xside*` / `ggside` layers are dropped with a warning. A faceted plot cannot carry an aligned group bar, so tracksplot stacks its tracks manually in one panel (offset per key, scaled by each key's max absolute value).
- With ~1000 cell columns each `geom_rect` is about one pixel wide, and its default outline covers the fill, so a mapped `fill` looks grey. Default `size=0` for such layers. A `geom_ribbon` with a mapped fill also needs `group` set per track and per group, or each track gets one fill.

**Why:** Both cost a render-and-look cycle to diagnose.

**How to apply:** Avoid facets when a plot needs side annotations. Zero the outline on dense rect/ribbon layers. Related: [[project-ggrust-tile-width-relative]].

---

## Source: project_pbmc3k_labels.md

---
name: project-pbmc3k-labels
description: "Bundled dataset is bone marrow (loader renamed pbmc3k -> bone_marrow 2026-11-25); its swapped/null cell_type_lvl1 labels were fixed 2026-11-22 (scanpy tutorial mapping)"
metadata:
  node_type: memory
  type: project
  originSessionId: 82ca22c0-b113-4735-9658-f8f67b33f30d
  modified: 2026-11-22T20:30:00.000Z
---

`cl.datasets.bone_marrow()` (renamed from `pbmc3k` on 2026-11-25; `pbmc3k` now loads the real 10x PBMC 3k (`pbmc3k_10x_pped.h5ad`, labels in `cell_type`, built by `scripts/build_pbmc3k.py`); file `bone_marrow_pped.h5ad`, hosted in the datavil/cellestial-datasets Hugging Face repo with the other bundled datasets) (17041 cells, samples s1d1/s1d3) is the bone marrow sample of the scanpy "Preprocessing and clustering" tutorial, not PBMC. Its `cell_type_lvl1` used to be wrong: `scripts/build_datasets.py` mistyped the tutorial mapping of `leiden_res_0.02` (clusters 2 "B Cells" and 3 "Erythroid" swapped, cluster 4 left null). Fixed 2026-11-22: the loader now downloads `pbmc3k_pped_v2.h5ad` (built by `scripts/fix_pbmc3k_labels.py`) with scanpy's mapping {0: Lymphocytes, 1: Monocytes, 2: B Cells, 3: Erythroid, 4: Erythroid}, no null labels. Record: `plans/pbmc3k_labels.md`.

**Why:** Old caches (`pbmc3k_pped.h5ad`) still carry the wrong labels and 1767 null cells; the versioned file name is what moves users off them.

**How to apply:** Tests that need null group rows must blank cells themselves (the bundled column has none). HBB is ambient in every cell, so do not use it as an erythroid-only marker; GYPA/CA1 are cleaner. Related: [[project-math-audit-open-findings]].
## Source: project_build_frame_enum.md

---
name: project-build-frame-enum
description: build_frame returns categorical metadata as pl.Enum (source category order); check isinstance(dtype, (pl.Categorical, pl.Enum)) and cast to String before comparing/joining with strings
metadata:
  type: project
---

Since 2026-11-18 (branch `claude/fix-frames-2b9508`), `build_frame` turns categorical metadata into a `pl.Enum` in the source category order, because ggrust only carries factor order (`factor_levels`) for `pl.Enum`; a `pl.Categorical` is ordered by first appearance (Visium clusters legend read 0, 2, 3, ...).

**Why:** `dtype == pl.Categorical` is False for an Enum, and polars raises on `is_in` / `==` with a value that is not a category, on Enum vs String joins, and on concat of different Enums.

**How to apply:** Test categorical columns with `isinstance(dtype, (pl.Categorical, pl.Enum))`. Validate user group values against the column first (as `_filter_groups` does) or `.cast(pl.String)` before comparing or joining. Related: [[project-polars-drop-null-gotcha]].

---

## Source: feedback_quick_plots_keep_default_fill.md

---
name: feedback-quick-plots-keep-default-fill
description: Convenience/quick plots like highest_expressed_genes keep their default per-category fill; the no-hidden-promotion rule is not applied there
metadata:
  node_type: memory
  type: feedback
  originSessionId: 8e6ad63f-f0a8-463a-bd57-6e93b380b314
  modified: 2026-11-18T11:29:19.373Z
---

`highest_expressed_genes` fills each box by gene by default, and that stays. The user reverted its removal on 2026-11-18: it is a convenience function, so strict convention work is not worth it there.

**Why:** the "no hidden aesthetic promotion" rule targets `group_by` in the general plots (ridge, violin, ...), where users wire aesthetics themselves. Quick one-call plots are meant to look finished with no extra arguments.

**How to apply:** don't strip default colouring from quick/convenience plots (`cellestial/single/quick/`) for convention's sake; ask first. Renames to the `geom_color`/`geom_fill` convention still apply. Related: [[feedback-no-hidden-aesthetic-promotion]].

## Source: project_layer_zero_mapping.md

---
name: project-layer-zero-mapping
description: "Deferred `+` layers read the plot's aesthetics from layer 0; any underlay drawn before the main geom must carry the same mapping"
metadata:
  node_type: memory
  type: project
  originSessionId: 5ae6cdee-a77d-4b67-b53d-a5d1787be919
  modified: 2026-11-22T16:19:58.583Z
---

Deferred layers (`ondata_legend`, `highlight`, `stream`, `bracket`, `cluster_outlines`, ...) find `x`/`y`/`color` with `get_mapping(plot, index=0)`, i.e. from the first layer. Adding a layer under the main `geom_point` (the `outline=True` outline/gap layers in `dimensional`, added 2026-11-22) broke `ondata_legend` with "`group_by` is present neither as argument nor in the plot aesthetics".

**Why:** the fix stayed local to `dimensional`: the underlay layers carry the points' full mapping, with constant `color`/`fill`/`size` overriding it, plus `show_legend=False` and `tooltips="none"`. ggrust lets a constant override a mapped aesthetic and adds no legend entry.

**How to apply:** when drawing anything beneath a plot's main layer, give it the main layer's mapping (constants override), or `+` layers will read the wrong layer. Related: [[project-deferred-layers-read-frame]].

- Logo: the design record, final assets and generator live in [design/logo/](design/logo/README.md). Read it before any re-design.

## Source: project_atlas_container.md

---
name: project-atlas-container
description: cytoplex Atlas support routes through `_AtlasContainer`; one `select` per frame, rankings and dendrograms are computed on request, unique string columns make every read slow
metadata:
  type: project
---

cytoplex `Atlas` support goes through `_AtlasContainer` in `frames/_container.py`, next to the MuData one ([[project-mudata-container]]).

**Why:** every read of an Atlas runs its lazy plan, so a frame must come from a single `Atlas.select` call; names and embedding widths come from `features()` / `schema()`, which read nothing.

**How to apply:**
- Never add per-column or per-embedding reads to a plot; extend `read_observations` instead.
- An Atlas stores no results. `_AtlasContainer.ranking` / `.dendrogram` compute them and return a small AnnData in the stored layout, so plot code has one path. `elbow` reads the variances kept with the PCA (cytoplex 0.2.1 or later; older stores have none).
- cytoplex's ranking reads the layer the latest step wrote, while plotted values read the default layer; the two can differ, by design.
- scipy rounds p-values below 1e-307 to zero and cytoplex does not: clip before comparing volcano heights.
- Explicitly reading a stale column raises; reading the whole table leaves it out.
- Slow reads on stores with a unique string column per cell were cytoplex's bug, fixed in 0.2.1. For such problems see [[feedback-cytoplex-issues]].
- Several plots from one Atlas: share one `build_frame` through `frame=`, or `select_genes(ids).collect()`. Per-gene reads cost about 6x one joint read.

## Source: feedback_cytoplex_issues.md

---
name: feedback-cytoplex-issues
description: Problems caused by cytoplex get an issue at datavil/cytoplex, never a workaround in cellestial
metadata:
  type: feedback
---

When a problem seems to stem from cytoplex, open an issue at datavil/cytoplex instead of working around it in cellestial or telling users to.

**Why:** cytoplex is in its infancy and by the same author; it should be fixed at the source (user, 2026-12-13).

**How to apply:** confirm on cytoplex's current `main`, check `deviations.md` and existing issues first, and follow the issue format in cytoplex's AGENTS.md ("Bugs: open an issue"). See [[project-atlas-container]].

## Source: project_ggrust_image_reversed_axis.md

---
name: project_ggrust_image_reversed_axis
description: ggrust mirrors geom_imshow under scale_y_reverse (lets-plot kept it upright); spatial passes a flipped extent
metadata:
  type: project
---

ggrust draws `geom_imshow` upside down when the y axis is reversed; lets-plot kept the image upright. `spatial` therefore passes `extent=[-0.5, width - 0.5, height - 0.5, -0.5]` so the first row sits at y = 0.

**Why:** tissue images were upside down under correct spots from 0.61.0 to 1.0.2, unnoticed because tests only checked specs.

**How to apply:** check image plots by rendering real tissue and comparing spots with the tissue edge. `test_spatial_image_is_upright_under_the_spots` fails if ggrust changes this. Spot size uses `size_unit="x"` (axis units), so it follows `ggsize` and `crop`.

## Source: project_default_colors_by_position.md

---
name: default-colors-by-position
description: Category colors depend on position only; no count-based palette switch, filtered groups keep their color
metadata:
  type: project
---

Default category colors depend only on the position of a category in the column's full category list (`_categorical_scale`, `_CATEGORY_COLORS`: bright dusk, then darker, then lighter, 90 in all). Never choose a palette by the number of groups, and never number only the plotted groups.

**Why:** cellestial forbids unpredictable behavior. The first version switched to hue above 30 groups, which recolored every group, and `groups=`/`highlight` recolored the remaining ones. The user rejected the switch on 2026-12-20.

**How to apply:** pass the filtered `pl.Enum` column (its dtype keeps the dropped categories) to `_categorical_scale`. A dict of colors in `scale_color_manual` is no alternative: ggrust turns its keys into breaks, so absent groups show up in the legend. Layers that filter later (`highlight`) must add the scale for the groups that remain.

---

## Source: feedback_plain_legend_titles.md

---
name: feedback_plain_legend_titles
description: Legend titles are plain (not bold) in every plot
metadata:
  type: feedback
---

Legend titles are plain in every plot, never bold. The user chose "plain everywhere"
on 2026-12-20, after the themes turned out to disagree.

**Why:** the plots should look alike; bold was only in `annotated_heatmap` and the
distribution themes.
**How to apply:** set no `face="bold"` on `legend_title` or `title` in a theme. Users opt
in with `theme(legend_title=element_text(face="bold"))`.
