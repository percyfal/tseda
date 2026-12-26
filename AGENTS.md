# AGENTS.md

Guidance for working in this repository.

## Purpose

`tseda` is a Python library for tree sequence exploratory data
analysis. The code base currently builds on code base in
[tsbrowse](https://github.com/tskit-dev/tsbrowse) and retains some of
the functionality. `tseda` adds functionality to view the spatial
distribution of population data and connect that information to the
genetic structure of the populations. There is a click CLI to
preprocess tree sequence files (`tskit` format) and an app based on
Python `Panel` for visualisations.

The most important goal is a **library of reusable tree sequence
plots** (`tseda.plots`). Each plot works on its own in a notebook, has
its own options and controls, and is built from the layers below, so
that the package is modular. The app is the other important part and
continues to be developed, including new pages. It is a composition: it
glues together plots of choice and keeps no plotting logic of its own,
so a page is made from plots, and a new kind of plot is built in the
library first.

## Code organisation

The code base was rewritten in layers (finished in December 2026; the
work was done on the `refactor` branch and has been merged into `main`).
Some older code remains (`datastore.py`, parts of `vpages/`) that mixes
plotting, computation and selection and is considered legacy: do not
extend it with new features, and move logic into the layers below when
you touch it. The history of the rewrite and the remaining work are in
`.claude/notes/` (local files, not committed to git); read them before
starting a task. Do not add `.claude/` to git or to `.gitignore`.

Layers; dependencies point downward only:

```text
app/        composes pages, sidebars, template (Panel); pages in vpages/
plots       tree sequence + plain sample sets in; calls compute, composes
            widgets, has its own controls (tseda/plots/, being introduced)
selection   which samples / sample sets / windows are active
compute     pure functions on tskit objects and DataFrames (tseda/compute/)
widgets     plotting widgets: plain inputs in, draw, emit events
```

- Widgets take plain inputs (arrays, DataFrames, `tskit.TreeSequence`,
  colour maps) as `param` parameters. They never import `DataStore`.
- Plots (`tseda/plots/`) are the plots a notebook user wants: they take a
  `tskit.TreeSequence` and plain inputs (`sample_sets: dict`, names,
  colours), call `compute` and compose widgets, and carry their own
  options as `param` parameters plus a `controls` panel, so the same
  plot and options work in a notebook and in the app. They never import
  `DataStore`, `selection` or `vpages`. A page in `vpages/` only reads the
  datastore and the selection, passes plain inputs to a plot, puts the
  plot's `controls` in its sidebar and passes selection changes on.
  Notebooks import `tseda.plots`, never `vpages`.
- The plots are the main product and the app composes them (the app
  and its pages are developed further too): the
  statistics, iGNN, structure, trees and map plots have moved, and the
  pages left in `vpages/` show tables. Plotting and options still in
  `vpages/` are legacy (see above); do not add new features there, but
  build them as a plot in `tseda/plots/` (see "Making a new plot").
- Compute code does no plotting, holds no Panel widgets and keeps no
  application state, so it can be tested and used from notebooks.
- `tests/test_layering.py` enforces the import rules: `compute`, `widgets`
  and `plots` never import `vpages`, `datastore` or `app`; `plots` does not
  import `selection`; `widgets` import neither `plots` nor `selection`;
  `compute` imports neither `widgets`, `plots`, `selection` nor Panel,
  HoloViews or Bokeh; `selection` imports neither the app layers, `plots`
  nor `widgets`. If the test fails, move the code down a layer rather
  than loosening the test.
- Work in very small steps; each step should leave the app working.

### Branching

- `main` is the default branch. Work happens on `feature/<topic>` or
  `chore/<topic>` branches created from `main` and is merged back into
  `main` by pull request. A pre-commit hook refuses direct commits to
  `main`.
- `refactor` was the working branch of the rewrite. It is merged into
  `main`; do not start new work on it.

### Pull requests

Only prepare or open a pull request when asked. Target branch is
`main` (see above).

- Keep each PR to one logical change, small enough to review in one
  sitting; split larger work into stacked PRs.
- Write the description so it stands alone: it is read by CodeRabbit
  and may also be pasted, with the diff, into a second LLM (e.g.
  ChatGPT) on the author's local client, which has no access to this
  repository or to local notes. State what changed, why, which roadmap
  step or backlog item it belongs to (spell it out; do not just link the
  notes), how it was tested, and anything the reviewer should check closely or
  that is deliberately left out.
- Do not reference local-only files (e.g. `.claude/`) as the sole
  explanation of anything in the PR.
- Review comments from CodeRabbit are suggestions: address real
  problems, and reply with a reason when declining one. Do not
  silence a finding by deleting the test or code that triggers it.

## Making a new plot

A new plot is a class in `tseda/plots/` that works on its own in a
notebook; an app page then glues plots together (it reads the datastore
and the selection, passes plain inputs to a plot and puts the plot's
`controls` in its sidebar). Add a page for the plot only when asked. The
page `docs/own-plot.qmd` ("Make your own plot") builds
one step by step and is run by `tests/test_docs_own_plot.py`; read it
first and copy its structure.

1. **Put each piece in its layer.**
   - Computation is a pure function in `tseda/compute/` that takes
     `tskit` objects and returns a DataFrame (one row per window or
     bin, one column per sample set or pair). It goes in the module of
     its topic (`compute/stats.py` for windowed statistics; a new module
     for a new topic). Reuse the helpers there: `windows_from_size` and
     `window_breakpoints` for windows, `check_sample_sets` for the
     sample sets, `key_index` for the column labels. It has a
     Google-style docstring with a doctest, is exported in
     `compute/__init__.py` and gets a test on a tiny tree sequence with
     values worked out by hand.
   - Use an existing widget in `tseda/widgets/` if one fits. A new
     widget takes plain inputs (a DataFrame, colours), draws them and
     does no computation.
   - The plot is in `tseda/plots/` and composes the two. Never import
     `DataStore`, `selection`, `vpages` or `app` in these layers;
     `tests/test_layering.py` fails if you do.
2. **Choose the base class** (`tseda.plots`): `SampleSetsPlot` for a plot
   of a tree sequence and sample sets, `TreeSequencePlot` for a tree
   sequence alone, `BasePlot` for neither. `_build` below is the hook of
   `TreeSequencePlot` and its subclasses; a direct `BasePlot` subclass
   writes `_redraw` and `__panel__` itself, as `MapPlot` does.
3. **Reuse the option mixins** `HasHeight`, `HasTitle` and
   `HasLegendPosition` (`tseda.widgets`) for these options, in the plot
   and in a widget; the values of `legend_position` are
   `LEGEND_POSITIONS`. Redeclare only the default or the doc, for example
   `height = param.Integer(default=300)`. Do not copy the declaration.
4. **Write the plot.**
   - Options are `param` parameters. Name every parameter that redraws
     the plot in `_watched`, mixin options included; the names of the
     base classes are added for you. A contract test fails for a plot
     that has `height`, `title` or `legend_position` and does not watch
     it.
   - `_build` returns a list of Panel objects made from the current
     parameters. Get the sample set labels with `_populated` and
     `_labels`, which refuse duplicate names. Anything that must exist
     before the first drawing is made in `_setup`. Keep the widget of
     the current drawing as an attribute (a Panel layout wraps it), so
     that it can be reached in a test: set it to `None` in `_setup` and
     in the branch that draws a message.
   - `controls` is a property that returns `self._assemble(...)` with the
     widgets of the plot's own options (a `pn.Param` of those
     parameters). `height`, `title` and `legend_position` are set in code
     and are not among the controls, as in the other plots. Without
     options of its own it stays empty.
   - Missing or unusable input (no tree sequence, no samples, times that
     the computation cannot use) shows a `pn.pane.Markdown` message in
     bold that says what to give, like `**Give sample sets ...**`;
     invalid input (two sample sets with the same name) raises
     `ValueError`.
   - A plot is updated by assigning to a parameter. Assign a new dict or
     list; changing one in place does not redraw.
   - A plot whose widgets take the colours as they are (a `colors`
     parameter) can list `RecolorsInPlace` before its other base classes
     and write `_recolor`: new colours alone are then given to the
     widgets and the plot is not computed again, as in `PCAPlot`.
   - Give the class a docstring with `Attributes` (the widget
     attributes) and a doctest on a tiny tree sequence. Import it in
     `tseda/plots/__init__.py` and add it to `__all__` (the contract
     tests in `tests/test_plots_contract.py` then cover it). Keep the
     module free of `noqa` and new per-file ignores.
5. **Test the plot** in `tests/` on a tiny synthetic tree sequence (the
   `small_ts` fixture in `tests/conftest.py`, or
   `tskit.Tree.generate_balanced`):
   - the options reach the figure (read them back from the widget);
   - a change of each option redraws, and `param.update` redraws once
     (count the calls of `_build`, as `count_builds` does in
     `tests/test_plots_pca.py`);
   - the empty and the invalid input behave as in step 4;
   - the widgets of `controls` drive the plot (find the widget and set
     its value; an empty container is not a test).

   Do not write a test that cannot fail, such as one that only checks a
   shape or the type of an object.
6. **Document it** with a section in `docs/notebook.qmd`, before
   "Conclusion", whose cells use the plot on the test data. The cells run
   when the site is built. Quarto may not be installed locally; the cells
   can be run with nbclient instead.
7. **Check and send.** Stage the changed and the new files by name, run
   `uv run prek run --all-files` (it skips untracked files), `uv run pytest` and
   `uv run pytest --doctest-modules src/tseda`. One logical change per
   pull request, with a description that stands alone (see "Pull
   requests").

## Layout

<!-- markdownlint-disable MD013 -->

| Path                 | Role                                                        |
|----------------------|-------------------------------------------------------------|
| `src/tseda/`         | Python package                                              |
| `src/tseda/compute/` | pure computation on `tskit` objects                         |
| `src/tseda/widgets/` | plotting widgets (`param.Parameterized` + `__panel__`)      |
| `src/tseda/plots/`   | the library of plots, with controls (notebook and app)      |
| `src/tseda/vpages/`  | application pages (partly legacy, keep them thin)           |
| `docs/`              | project documentation                                       |
| `tests/`             | pytest tests (doctests also run via `--doctest-modules`)    |
| `.claude/notes/`     | local planning notes (not committed): roadmap, backlog      |

<!-- markdownlint-enable MD013 -->

## Environment

The project uses [uv](https://docs.astral.sh/uv/); do not use pixi, pip
or conda. Dependencies are in `pyproject.toml` and locked in `uv.lock`.

- `uv sync`: create `.venv` with the project and the `dev` group
  (pytest, basedpyright, ruff, prek, jupyter).
- `uv sync --group docs`: add what is needed to build the documentation
  (Quarto itself must be installed separately).

Run commands in the environment with `uv run <cmd>`. Ask before
`uv add`, `uv remove`, `uv lock` or `uv sync`, as they change the
environment or the lock file.

## Common commands

- Lint staged code: `uv run prek run`; all code:
  `uv run prek run --all-files` (prek is a drop-in replacement for
  pre-commit and reads `.pre-commit-config.yaml`)
- Unit tests: `uv run pytest` (incomplete, and some tests are
  currently non-functional; a failure here is not necessarily a regression)
- Preprocess trees:
  `uv run python -m tseda preprocess tests/data/test.trees.tsz`
- Launch server:
  `uv run python -m tseda serve tests/data/test.trees.tsdate.tseda`
- Download the example data set (Zenodo, 114 MB; `src/tseda/datasets.py`):
  `uv run python -m tseda example`; it prints the path of the file. Tests
  and CI never download it; they use the files in `tests/data/`.
  `example monkeyflower-genes` downloads the gene annotation (GFF3,
  mimubase.org, 34 MB); show it with
  `tseda serve FILE --annotation GFF --sequence LG4`.
- Build documentation: `quarto render docs`

## Conventions

- Format with ruff (line length 79, see `pyproject.toml`); do not
  hand-format.
- Ruff checks docstrings (Google style) and extra rule families. Legacy
  modules are exempt via `per-file-ignores` in `pyproject.toml`; new code
  (`compute/`, `widgets/`, `plots/`, tests) must pass without exemptions. Do not
  add new entries to that list, and do not silence a rule with `noqa`
  unless the reason is stated next to it.
- Type checking: `uv run basedpyright` (slow; run by hand or as the
  manual hook `uv run prek run --hook-stage manual`).
- CLI commands are defined in `src/tseda/__main__.py` with `click`.
  Shared options are small decorator helpers (e.g. `log_filter_option`,
  `log_level`); reuse them instead of redeclaring options.
- New compute functions, widgets and plots get a test in `tests/` that uses a
  tiny synthetic input (e.g. `tskit.Tree.generate_balanced`) rather
  than a large data file.

### Documenting Python functions (Google style)

Every public function gets a docstring in Google style:

- Start with a one-line summary in the imperative mood.
- Include `Args:`, `Returns:` and `Raises:` where they apply.
- Add type hints; do not repeat types in the docstring.
- For array-like arguments and return values, state the shape or the
  meaning of rows and columns.
- Add an `Examples:` section when it clarifies usage. Doctests run
  with `pytest --doctest-modules`, so examples must be correct and
  deterministic.

Example (illustrative; the real `windowed_stat` is in
`tseda.compute.stats` and differs in details):

```python
def windowed_stat(
    ts: tskit.TreeSequence,
    sample_sets: dict[str, list[int]],
    stat: Literal["diversity", "Tajimas_D"] = "diversity",
    windows: int | Sequence[float] | None = None,
) -> pd.DataFrame:
    """Compute a statistic per sample set in genomic windows.

    Thin wrapper around the matching `tskit.TreeSequence` method. It
    does no plotting and holds no application state.

    Args:
        ts: Tree sequence to analyse.
        sample_sets: Mapping from sample set name to sample node ids.
            Sets must be non-empty.
        stat: Name of the statistic to compute.
        windows: Number of equal-width windows, explicit window
            breakpoints, or `None` for one window spanning the genome.

    Returns:
        Data frame with one row per window (indexed by window start)
        and one column per sample set, in the order of `sample_sets`.

    Raises:
        ValueError: If `stat` is unsupported or a sample set is empty.

    Examples:
        >>> ts = tskit.Tree.generate_balanced(4).tree_sequence
        >>> df = windowed_stat(ts, {"a": [0, 1], "b": [2, 3]}, windows=2)
        >>> df.shape
        (2, 2)
    """
```

### Code style

- Prefer clarity over cleverness. Use plain, readable code; name
  things for what they mean; avoid dense one-liners and obscure
  tricks.
- Keep functions small and single-purpose. If a function needs a long
  comment to explain its sections, split it.
- Keep changes small and focused. One logical change per commit or PR;
  no drive-by refactors or reformatting of unrelated code.
- Present larger code suggestions (multi-file or multi-hunk changes) as
  a patch file in unified diff format, saved in `patches/` (create it
  if missing; do not commit it), to be reviewed and applied with
  `git apply`, instead of editing the files directly. Small, targeted
  edits can still be made directly.

## Cautions

- Work inside the project folder.
- Do not write to `/tmp` (or any scratchpad outside the project). Put
  temporary or staged files under the project, e.g. `patches/`.
- Do not commit or push anything (no `git commit`, `git push`, or
  PRs) unless explicitly asked. Leave changes in the working tree.
- Ask before running commands that install, update or delete things.
- The test suite is incomplete. Do not treat a green or red pytest run
  as proof either way.
