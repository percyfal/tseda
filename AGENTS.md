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

## Refactor in progress

The code base is being rewritten on the `refactor` branch. The old code
(`datastore.py`, most of `vpages/`) mixes plotting, computation and
selection and is considered legacy: do not extend it with new
features. The plan is in `.claude/notes/refactor-roadmap.md` (a local file,
not committed to git); read it before starting a task and keep to its
step order. Do not add `.claude/` to git or to `.gitignore`.

Target layers; dependencies point downward only:

```text
app/        composes pages, sidebars, template (Panel)
selection   which samples / sample sets / windows are active
compute     pure functions on tskit objects and DataFrames (tseda/compute/)
widgets     plotting widgets: plain inputs in, draw, emit events
```

- Widgets take plain inputs (arrays, DataFrames, `tskit.TreeSequence`,
  colour maps) as `param` parameters. They never import `DataStore`.
- Compute code does no plotting, holds no Panel widgets and keeps no
  application state, so it can be tested and used from notebooks.
- Work in very small steps; each step should leave the app working.

### Branching

- `main` is not touched during the rewrite.
- Day-to-day work happens on `refactor`. Larger features are built on
  `feature/<topic>` branches created from `refactor`, and are merged
  back into `refactor` by pull request.
- Never open a pull request against `main` unless asked.

### Pull requests

Only prepare or open a pull request when asked. Target branch is
`refactor` (see above).

- Keep each PR to one logical change, small enough to review in one
  sitting; split larger work into stacked PRs.
- Write the description so it stands alone: it is read by CodeRabbit
  and may also be pasted, with the diff, into a second LLM (e.g.
  ChatGPT) on the author's local client, which has no access to this
  repository or to local notes. State what changed, why, which roadmap
  step it belongs to (spell it out; do not just link the notes), how
  it was tested, and anything the reviewer should check closely or
  that is deliberately left out.
- Do not reference local-only files (e.g. `.claude/`) as the sole
  explanation of anything in the PR.
- Review comments from CodeRabbit are suggestions: address real
  problems, and reply with a reason when declining one. Do not
  silence a finding by deleting the test or code that triggers it.

## Layout

<!-- markdownlint-disable MD013 -->

| Path                 | Role                                                        |
|----------------------|-------------------------------------------------------------|
| `src/tseda/`         | Python package                                              |
| `src/tseda/compute/` | pure computation on `tskit` objects (new; roadmap Step 3)   |
| `src/tseda/widgets/` | plotting widgets (`param.Parameterized` + `__panel__`; new) |
| `src/tseda/vpages/`  | application pages (legacy, being replaced)                  |
| `docs/`              | project documentation                                       |
| `tests/`             | pytest tests (doctests also run via `--doctest-modules`)    |
| `.claude/notes/`     | local planning notes (not committed), e.g. the roadmap      |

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
- Build documentation: `quarto render docs`

## Conventions

- Format with ruff (line length 79, see `pyproject.toml`); do not
  hand-format.
- Ruff checks docstrings (Google style) and extra rule families. Legacy
  modules are exempt via `per-file-ignores` in `pyproject.toml`; new code
  (`compute/`, `widgets/`, tests) must pass without exemptions. Do not
  add new entries to that list, and do not silence a rule with `noqa`
  unless the reason is stated next to it.
- Type checking: `uv run basedpyright` (slow; run by hand or as the
  manual hook `uv run prek run --hook-stage manual`).
- CLI commands are defined in `src/tseda/__main__.py` with `click`.
  Shared options are small decorator helpers (e.g. `log_filter_option`,
  `log_level`); reuse them instead of redeclaring options.
- New compute functions and widgets get a test in `tests/` that uses a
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

Example (illustrative; `windowed_stat` is planned for roadmap Step 3
and does not exist yet):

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
