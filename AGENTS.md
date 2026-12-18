# AGENTS.md

Guidance for AI coding agents working in this repository. Zed may read this file
from the workspace root and inject it as project context; keep it accurate and up
to date.

## How this file works

This file is the single source of truth for how the `apantias` project is
structured, which tools are used, and how code should be written and verified.
When you start a Zed agent session, this context is injected automatically.
The agent must follow the conventions, commands, and guardrails listed here
unless the user explicitly overrides them in chat.

## Agent workflow for every task

When implementing a feature or fix, the agent should:

1. Use the project layout and module responsibilities described in [Layout](#layout).
2. Follow the conventions in [Conventions](#conventions).
3. Prefer the native tools listed in [Tool reference](#tool-reference) over
   shelling out.
4. After making changes, run the verification steps in [Verifying changes](#verifying-changes),
   starting with the narrowest checks (e.g., single file diagnostics) and
   progressing to broader ones.
5. If a proposed implementation would require changing any convention, tool,
   project rule, or this file itself, pause and ask the user for approval
   before proceeding.

## Project

`apantias` is a Python (>= 3.12) library for analyzing data from the **DANAE
experiment on HEPHY**. It loads a single `settings.yaml`, validates it, starts one
Dask cluster, and runs one or more analysis pipelines over HDF5/Zarr data.

## Environment & tooling

- **Package manager:** [`uv`](https://docs.astral.sh/uv/). Go through `uv run`
  so commands execute inside the project venv (`.venv`, Python 3.12).
- **Lint/format:** `ruff` (config in `pyproject.toml`).
  - `line-length = 120`
  - Lint `extend-select = ["E", "W", "I", "B", "UP"]`
  - `format.preview = true`
- **Type check:** `pyright` in **strict** mode, with several relaxed
  `reportUnknown*`/`reportOptional*` warnings for dask/zarr stub gaps.
- **Tests:** `pytest`, `testpaths = ["tests"]`, `pythonpath = ["src"]`.
- **Hooks:** `pre-commit` runs `ruff --fix`, then `ruff-format` (tests are not run on
  commit; run `uv run pytest` manually or in CI).

### Resolved versions

| Tool | Version | Source of truth |
| --- | --- | --- |
| Python | 3.12 | `.python-version` / `.venv` |
| ruff | 0.15.2 | `uv.lock` / `.venv/bin/ruff` |
| pyright | 1.1.414 | `uv.lock` / `.venv/bin/pyright` |
| pytest | 9.1.1 | `uv.lock` / `.venv/bin/pytest` |
| pre-commit | 4.7.0 | `uv.lock` |

Re-check with `uv run <tool> --version`.

## Layout

```
src/apantias/
  __init__.py      # public API surface; reads version from installed metadata
  settings.py      # Pydantic settings models + YAML load/validate/print
  runtime/         # cluster init, resource detection (SLURM/cgroup/psutil)
  preflight/       # PreflightValidator (standalone utility; also invoked
                   # automatically by StandardPipeline.run())
  pipelines/       # Analysis pipelines (one module per pipeline).
                   # Each pipeline is a sequence of isolated stages:
                   # read inputs from Zarr, compute via Dask, write output to Zarr.
  processing/      # axis, reductions, stats
  storage/         # hdf5, zarr, bin, outputs, paths
  fitting/         # gaussian_mixture
  inspect/         # h5 inspection
  plot/            # plotting (matplotlib/bokeh)
tests/             # pytest suite mirroring the modules above
```

## Conventions

- **Type hints everywhere.** pyright strict is enforced; annotate new code fully.
  Prefer `from __future__ import annotations` and `TYPE_CHECKING` imports for
type-only dependencies (as done in `pipelines/standard.py`).
- **Style:** match surrounding code. Ruff enforces import order (`I`), f-strings
  (`UP`), and common bugbears (`B`).
- **Tests live in `tests/`** and are named `test_*.py`; test functions are typed
  (`def test_x() -> None:`). Use `tmp_path` and `monkeypatch` fixtures.
- **Test the detector layout with asymmetric geometry** (`n_rows != n_cols`)
  wherever the `(n_frames, n_rows, n_reps, n_cols)` layout is involved, so a
  transposed spatial axis is observable.
- **Mark slow tests** with `@pytest.mark.slow` so they can be deselected.
- **Public API** is re-exported through `src/apantias/__init__.py` (`__all__`).
- **Pipelines are step-isolated.** Every pipeline stage reads its inputs from the
  Zarr store, performs one analysis operation on `da.Array`, and writes the result
  back to Zarr. Do not build complex cross-stage dask computation graphs;
  downstream stages reload upstream outputs with `da.from_zarr` rather than
  reusing an in-memory graph. Optimize only after profiling proves a bottleneck.
- **Stage compute functions are pure ``(inputs, ctx)`` callables.** All runtime
  information (validated settings, active Dask client) flows explicitly through
  the `StageContext` (see `pipelines/standard.py`); stages never close over the
  pipeline instance or ambient scheduler state. The one deliberate eager
  compute is the slope statistics inside `mask_bad_slopes` (small array, avoids
  a Dask shuffle) — it runs on the pipeline's own client via `Client.as_current`.
- **Analysis stages are unconditional; do not add per-step `*_enabled` flags.**
  If a computation belongs to the standard analysis it is always a stage. A fit
  is therefore a normal stage like `median` or `slopes`.
- **A fit consumes the averaged `signals` array,** `(n_frames, n_rows, n_cols)`
  (the repetition axis is collapsed first), and emits one stacked array with a
  trailing parameter axis, e.g. `(n_rows, n_cols, n_params)`.
- **Every fit owns a `ParamSpec`** (`apantias.fitting.params.ParamSpec`), declared
  next to the fit function. The spec is the single source of truth for the parameter
  *order and labels*: pass `n_params=spec.n_params` to
  `apply_pixelwise` and attach `attrs=spec.to_attrs()` to the stage. Never
  hard-code parameter names or ordering in more than one place. Add new
  algorithms as new `(fn, ParamSpec)` pairs, not by editing existing ones.
- **Register fit stages with `make_pixel_fit_stage`.** New fit algorithms are
  added as `(fit_fn, ParamSpec)` pairs in `apantias.fitting` and registered with
  `make_pixel_fit_stage(...)` from `apantias.pipelines.fit_stages`. The factory
  wires `apply_pixelwise`, `n_params=spec.n_params`, worker-scaled tiling, and
  `attrs=spec.to_attrs()` together. Algorithm-specific settings are passed via
  `func_args`/`func_kwargs` so the per-pixel function remains a pure, picklable
  callable.
- **Labeled outputs are self-describing.** Stage `attrs` are written to both the
  Zarr array and the archived HDF5 dataset, so a fit's `param_names`,
  `param_units` and `param_descriptions` are readable from either store alone.
- **Size per-pixel batches from the worker count, not a setting.** Use
  `tiles_for_workers(len(client.scheduler_info()["workers"]))` (~4 tiles per
  worker) as `apply_pixelwise(..., n_tiles=...)`. The fit reads its own tile from
  Zarr on each worker; do not add a separate rechunk stage to feed it.
- **A fit must never raise on a bad pixel; return NaN parameters for pixels it
  cannot fit.** Keep failures observable rather than silent — expose a per-pixel
  status (e.g. a `converged` parameter in the `ParamSpec`) and/or an aggregate
  failure count, so downstream code and users can mask or report them.
- **Pipeline stages after common-mode correction must tolerate NaNs.** Slope
  outlier masking can introduce `NaN` values in `signals_corr` for ignored
  pixels. All downstream stages (`signals`, `pixel_fit`, etc.) must propagate
  NaNs safely and must not raise.
- **HDF5 archive metadata must be web-viewer compatible.** Attributes written to
  the final HDF5 archive (e.g. from a `ParamSpec`) should use types that standard
  h5 web viewers can render: flat lists/arrays of strings or scalars. Avoid
  nested containers, tuples, custom objects, and `None` values.
- **Documentation.** Every public function, class, and module gets a
  docstring; module docstrings state the module's responsibility and its key
  invariants (see `pipelines/standard.py`, `settings.py`). Comments explain
  *why*, not *what*: non-obvious constraints (axis layouts, chunk sizing,
  dtype promotions, scheduler binding, deliberate eager computes) get a comment
  at the point the assumption is made, and trivial code is not restated.
  Docstrings that contradict the code are defects: update them in the same
  commit, and flag wrong shapes/claims as bugs in review, not as nitpicks.
  Match the docstring style of the module being edited (Google `Args:/Returns:`
  in `processing/`, NumPy `Parameters`/`Returns` in `storage/`)

## Commands

```bash
uv sync --dev                 # install project + dev deps (may need network on first run)
uv run pytest                 # full test suite (~30 s; starts a Dask cluster)
uv run pytest -q              # quiet
uv run pytest -m "not slow"   # skip tests marked slow
uv run pytest tests/test_settings.py -k RangeSpec   # single file / test
uv run ruff check src/apantias                # what CI runs
uv run ruff check --fix .                     # autofix lint
uv run ruff format --check src/apantias tests # verify formatting
uv run ruff format src/apantias tests         # apply formatting
uv run pyright                                # full-project type check (~12 s)
uv run pre-commit run --all-files             # ruff --fix + ruff-format
```

CI (`.github/workflows/tests.yml`) runs `uv sync --dev`, then
`uv run ruff check src/apantias`, then `uv run pytest`.

## Tool reference

Use the most specific tool for the job; avoid shelling out when a native tool
exists.

### Confirmed available tools

These tools are available in this Zed agent session:

- **Read / explore:** `read_file`, `list_directory`, `find_path`, `grep`.
- **Edit:** `write_file` (create/overwrite), `edit_file` (targeted),
  `copy_path`, `move_path`, `delete_path`, `create_directory`.
- **Diagnostics:** `diagnostics` (LSP-backed pyright + ruff summaries).
- **Execute:** `terminal` (sandboxed; see [Sandbox](#sandbox)).
- **External:** `fetch` (URL → Markdown).
- **Orchestration:** `spawn_agent`, `list_agents_and_models`.
- **Interaction:** `ask_user`.

### Profile-dependent / not confirmed in this session

Tool availability depends on the active Zed agent profile. The following are
**not** available in the current session; do not rely on them unless you verify
they appear in your tool list:

- LSP code actions: `go_to_definition`, `find_references`,
  `get_code_actions`, `apply_code_action`, `rename_symbol`.
- `search_web`, `create_thread`.

## Zed/editor integration

- **Language servers:** `pyright` and `ruff` are configured via `pyproject.toml`
  (`[tool.pyright]` and `[tool.ruff]`). `ruff server` is the formatter.
- **Config reuse:** `[tool.ruff]` and `[tool.pyright]` are read by both the
  editor language servers and the CLI, so `diagnostics`, `uv run ruff`, and
  `uv run pyright` should agree once the venv is synced.
- **Virtualenv:** Zed auto-detects `.venv`. Keep it synced with `uv sync --dev`
  so the editor uses the same `ruff` and `pyright-langserver` versions as CI.
- **Verify after edits:** prefer the `diagnostics` tool for fast per-file
  feedback. If it reports stale or missing diagnostics, run `uv run ruff check`
  and `uv run pyright` directly.

## Verifying changes

1. After editing Python files, run `diagnostics` on the changed file
   (e.g., `diagnostics {"path": "src/apantias/foo.py"}`). The path-less
   `diagnostics {}` gives a project summary, but may only surface diagnostics
   for files already analyzed by the language server. If the summary is empty
   but you expect warnings, run `uv run pyright <path>` and
   `uv run ruff check <path>` directly.
2. Run `uv run ruff check src/apantias` to match CI.
3. Run `uv run ruff format --check src/apantias tests` to verify formatting.
4. Run targeted tests (e.g., `uv run pytest tests/test_settings.py -q`) before
   broader suites.
5. Run `uv run pytest -m "not slow"` to skip slow Dask-heavy tests.

## Maintaining this AGENTS.md

- This file is the source of truth for project conventions. The agent may
  propose improvements whenever necessary for correctness, reliability, or
  changing project/tooling needs.
- **After a change that establishes or alters a project-wide practice, revisit
  the [Conventions](#conventions) section and propose an update** (subject to the
  approval rule above), so this file does not drift from the code.
- **Before modifying this file, the agent must ask the user for explicit
  approval** using the session's `ask_user` tool.
- The agent must not edit this file until approval is received.
- If `ask_user` is unavailable, explain the proposed change in chat and wait
  for explicit user approval before proceeding.

### Changes that require user approval

The following are examples of changes that must be approved before the agent
edits this file or applies them to the project:

- Adding, removing, or replacing a tool (e.g., switching from `ruff` to another
  linter, or from `pytest` to another test runner).
- Changing the project directory layout or module responsibilities.
- Relaxing settings validation rules such as `extra="forbid"`.
- Changing the Python version, pyright mode, or lint rule set.
- Adding new external dependencies or dependency categories.
- Changing CI commands or the release process.

## Guardrails & gotchas

### Pipeline architecture

- **One analysis step per stage.** Each pipeline stage performs a single,
  self-contained transformation of its inputs.
- **Inputs come from Zarr.** Stages must read their inputs from upstream Zarr
  outputs or from the raw Zarr produced by preprocessing. Avoid passing
  in-memory dask graphs between stages.
- **Outputs go to Zarr.** Every stage materializes its result to the temporary
  Zarr store. Only outputs tagged for archiving are copied to the final HDF5
  archive, and that copy happens after the pipeline computation succeeds.
- **No complex fused graphs.** Do not combine multiple analysis steps into one
  distributed dask graph across stage boundaries. Simplicity and debuggability
  take priority over premature optimization.
- **New pipelines are sibling modules.** Add new analysis pipelines as new
  modules under `src/apantias/pipelines/`, following the same step-isolated
  pattern.
- **Stages may declare an optional `archive_chunks` hint.** Use it when a
  stage's first axis is not a frame axis so the final HDF5 chunk layout stays
  sensible for arbitrary array outputs.

<a id="sandbox"></a>
### Sandbox

- The `terminal` tool is sandboxed. Network is off by default; `uv sync`/
  `uv lock` need outbound access to `pypi.org` and `files.pythonhosted.org`
  (request via `allow_hosts`). If running anything you cant run in the sandbox is
  necessary, provide a explanation why and ask the user to run it manually.
- Writes are limited to the project and `/tmp`; `.git` is read-only. Git commits,
  branches, or tags require `unsandboxed: true`. This is intended, dont run any git
  commands that modify things.

### Project-specific rules

- **Do not hand-edit generated artifacts:** `default.yaml` / `default*.json`,
  `tests/fixtures/`, `*_data/`, `dist/`, and `.venv/` are gitignored. Generate
  settings via `apantias.settings.load_config(None)` instead of writing YAML by hand.
- **Settings are strict:** `extra="forbid"` and every non-excluded field must be
  present in the YAML — `load_config` raises `ValueError` listing missing fields
  rather than silently using defaults. When adding a setting, add it to the model
  *and* to any test fixture YAML that asserts completeness.
- **Settings schema backward compatibility is not required.** When the settings
  model changes, existing user `settings.yaml` files may become invalid. The
  canonical way to obtain a valid config is
  `apantias.settings.load_config(None)`, which generates an up-to-date
  `default.yaml`. Users should regenerate their config from the default rather
  than expecting old files to keep working.
- **Version comes from installed package metadata** (`importlib.metadata`), so
  the project must be installed (`uv sync`, i.e. `tool.uv.package = true`);
  otherwise `__version__` falls back to `0.0.0+unknown`.
- **Network** is required for `uv sync` and the first `pyright` run (it fetches
  node). Offline, rely on the existing `.venv` and installed tools.
- **Resource detection** (`runtime/resources.py`) reads SLURM env vars, cgroup
  limits, then psutil; tests monkeypatch
  `apantias.runtime.resources.get_resources` to avoid environment-dependent hangs.

### Git

- Do not commit, branch, or tag unless explicitly asked.

## Review

`CODEOWNERS` assigns all paths to `@shakamaran`.
