# Plan: Modern Python Project Environment Scaffold

## Goal

Establish a modern Python development environment for the `isic2018-vibe`
repository (an ISIC 2018 skin-lesion project intended to use Hydra for
configuration). The repository currently contains only agent instructions
(`CLAUDE.md`, `AGENTS.md`) and tooling config (`.claude/`, `.codex/`); there is
no Python project yet.

The scaffold must provide:

- `uv` as the dependency/environment manager.
- `pyproject.toml` with runtime and a separate development dependency group.
- A pinned Python version (3.12).
- `ruff` configured with line length 120 (lint + format).
- Pylance/Pyright **strict** type checking.
- A standalone coding-standards documentation file.
- A `pre-commit` config running ruff (check + fix + format) and YAML checks
  (for Hydra configurations).
- A `.gitignore` suitable for Python.

## Decisions (confirmed with user)

- **Python version:** 3.12. `.python-version` contains `3.12`, pinning local
  development to the 3.12 series (the latest installed/available 3.12.x patch);
  package metadata uses `requires-python = ">=3.12"` to allow newer 3.x
  interpreters for consumers. (Patch-pinning, e.g. `3.12.x`, or upper-bounding
  to `">=3.12,<3.13"` can be adopted later if needed.)
- **Layout:** `src` layout with import package `isic2018` (`src/isic2018/`).
- **Tests:** include `pytest` in the dev dependency group with a minimal smoke
  test.

## Proposed Implementation

### 1. `pyproject.toml`

Hand-author rather than relying on `uv init` output, for full control. Contents:

- `[project]`
  - `name = "isic2018"`, `version = "0.0.0"`, `requires-python = ">=3.12"`.
  - `description`, `readme = "README.md"`, empty `dependencies = []` initially
    (runtime deps such as Hydra/PyTorch are added later as the project grows).
- `[build-system]` using `hatchling` (works cleanly with the `src` layout).
  Set `[tool.hatch.build.targets.wheel] packages = ["src/isic2018"]` explicitly
  so the package path is unambiguous rather than relying on auto-discovery.
- Dev dependencies declared via the **top-level** `[dependency-groups]` table
  (PEP 735) with a `dev = [...]` group — *not* nested under `[tool.uv]`. This is
  uv's supported mechanism for a separate, non-published development group and
  is installed by default on `uv sync`. Dev group contents:
  - `ruff`
  - `pyright` (CLI counterpart of Pylance, so type checks run in CI/pre-commit
    and not only in the editor)
  - `pre-commit`
  - `pytest`

  Dev tools are listed without upper bounds in `pyproject.toml`; the committed
  `uv.lock` is the single source of reproducibility (exact pinned versions).
  Pre-commit hook `rev`s are pinned independently because pre-commit runs hooks
  in its own isolated environments, not from `uv.lock`.
- `[tool.ruff]`
  - `line-length = 120`, `target-version = "py312"`.
  - `[tool.ruff.lint]` with a reasonable default rule set (e.g. `E`, `F`, `I`,
    `UP`, `B`, `SIM`), keeping it conservative to avoid churn.
  - Ruff formatter enabled (default).
- `[tool.pyright]`
  - `typeCheckingMode = "strict"`.
  - `include = ["src", "tests"]`, `pythonVersion = "3.12"`, and for the
    repo-local uv environment `venvPath = "."` with `venv = ".venv"` so Pylance
    and the `pyright` CLI resolve the same interpreter (a wrong split here is a
    common cause of editor/CLI type-check disagreement).
- `[tool.pytest.ini_options]`
  - `testpaths = ["tests"]`. Import strategy is deliberately the **editable
    install** created by `uv sync` (the package resolves on `sys.path` without
    extra config), so `pythonpath` is intentionally omitted to avoid two
    overlapping mechanisms.

### 2. Package and test sources

- `src/isic2018/__init__.py` — package marker defining
  `__version__: str = "0.0.0"` (typed, so it is strict-mode clean).
- `tests/__init__.py` (optional) and `tests/test_smoke.py` — a trivial test,
  e.g. `assert isinstance(isic2018.__version__, str)`, kept minimal and
  Pyright-strict compatible, so the test suite and pytest wiring are
  verifiable.

### 3. Python version pin

- `.python-version` containing `3.12` so `uv` provisions a matching
  interpreter.

### 4. Coding standards document

- `docs/coding-standards.md` describing the project conventions:
  - Tooling: uv, ruff (lint + format, line length 120), Pyright/Pylance strict.
  - Typing expectations under strict mode (annotate public functions, avoid
    `Any`, prefer explicit types).
  - Formatting/import-ordering handled by ruff.
  - Pre-commit usage.
  - Hydra/YAML configuration conventions (where configs live, validation).
  - How to run checks locally (`uv run ruff check`, `uv run ruff format`,
    `uv run pyright`, `uv run pytest`, `uv run pre-commit run --all-files`).

### 5. `.pre-commit-config.yaml`

Hooks:

- `astral-sh/ruff-pre-commit`:
  - `ruff-check` with `--fix` (lint + autofix).
  - `ruff-format` (formatting).
  - Note: hook IDs have changed across Ruff versions (older `ruff` vs current
    `ruff-check`). The implementation must verify the hook IDs match the pinned
    `rev` of `ruff-pre-commit` being used.
- `pre-commit/pre-commit-hooks`:
  - `check-yaml` — validates YAML, including Hydra config files.
  - `end-of-file-fixer`, `trailing-whitespace` (low-risk hygiene hooks).

Hydra consideration: Hydra YAML configs are normally standard YAML and pass
`check-yaml`. If multi-document or custom-tag configs are introduced later,
`check-yaml` may need `args: [--unsafe]` or a targeted `exclude`. This is noted
in the coding-standards doc; the initial config uses default `check-yaml` since
no Hydra config files exist yet. Pin hook revisions to specific tags/SHAs for
reproducibility.

### 6. `.gitignore`

Python-focused ignore list: `.venv/`, `__pycache__/`, `*.pyc`, build/dist
artifacts, `.pytest_cache/`, `.ruff_cache/`, `.pyright`/type-check caches,
coverage files, and editor/OS noise (`.DS_Store`). `uv.lock` is **committed**
(application project), so it is not ignored. Hydra `outputs/` and
`multirun/` run directories are ignored in anticipation of Hydra usage.

### 7. Editor configuration

- **Decision: include `.vscode/settings.json`.** The user works in VS Code and
  the requirement is specifically Pylance strict mode, so committing the editor
  setting makes the intended experience reproducible. It sets
  `python.analysis.typeCheckingMode = "strict"`, sets
  `python.defaultInterpreterPath` to the conventional uv path
  `.venv/bin/python`, and adds a 120-column ruler. That path resolves once
  `uv sync` has been run and is harmless on a fresh checkout before then (the
  editor simply falls back until the venv exists).
  Type-check strictness is also driven by `[tool.pyright]` in `pyproject.toml`
  (editor-independent), so CLI/CI and editor stay consistent.

### 8. Environment realization

- Run `uv sync` to create `.venv`, resolve dependencies, install the project
  editable, and generate `uv.lock` (committed).
- Run `uv run pre-commit install` is a developer step documented in the
  coding-standards file (not required to land the scaffold).

## Affected Files and Components

New files:

- `pyproject.toml`
- `.python-version`
- `uv.lock` (generated by `uv sync`)
- `src/isic2018/__init__.py`
- `tests/test_smoke.py` (and optionally `tests/__init__.py`)
- `docs/coding-standards.md`
- `.pre-commit-config.yaml`
- `.gitignore`
- `README.md` (minimal; referenced by `pyproject.toml readme`)
- `.vscode/settings.json`

No existing files are modified. `plans/current.md` is this planning artifact.

## Testing

- Add `tests/test_smoke.py` (a minimal import/version assertion) to confirm the
  package is importable and the pytest wiring works.
- Validation steps after implementation:
  - `uv sync` succeeds and produces `uv.lock`.
  - `uv run ruff check .` and `uv run ruff format --check .` pass.
  - `uv run pyright` passes in strict mode on the scaffold.
  - `uv run pytest` passes.
  - `uv run pre-commit run --all-files` passes.

## Documentation

- `docs/coding-standards.md` is the dedicated coding-standards document.
- `README.md` is intentionally minimal: a one-line project description, a short
  "Getting started" section with the core setup commands (`uv sync`,
  `uv run pre-commit install`) and the common check commands, and a pointer to
  `docs/coding-standards.md` for conventions. Detailed standards live only in
  the coding-standards doc to avoid duplication.
- No changes to `CLAUDE.md` / `AGENTS.md` (out of scope).

## Open Questions / Assumptions

- Build backend is `hatchling` (decided, not optional) to avoid divergence
  during implementation.
- No runtime dependencies (Hydra, PyTorch, etc.) are added yet; they are
  introduced when actual project code begins.
