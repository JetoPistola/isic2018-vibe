# Coding Standards

This document describes the conventions for the `isic2018` project.

## Tooling

- **[uv](https://docs.astral.sh/uv/)** manages the Python version, the virtual
  environment, and dependencies. `uv.lock` is committed and pins the runtime and
  development dependency versions. (The build backend in `[build-system]` is
  constrained separately, as it is not part of `uv.lock`.)
- **[ruff](https://docs.astral.sh/ruff/)** handles linting, autofixing, import
  ordering, and formatting. Line length is **120**.
- **[Pyright](https://microsoft.github.io/pyright/)** (the engine behind the
  Pylance VS Code extension) runs in **strict** mode. The CLI (`pyright`) and
  the editor share the same configuration via `[tool.pyright]` in
  `pyproject.toml`, so results stay consistent.

## Python Version

- Local development targets the **Python 3.12** series (`.python-version`
  contains `3.12`).
- Package metadata uses `requires-python = ">=3.12"`. Newer Python 3.x versions
  are permitted but are not actively validated; assume 3.12 unless a newer
  version has been explicitly tested.

## Typing

Strict type checking is enforced. In practice:

- Annotate all public functions, methods, and module-level constants.
- Avoid `Any`; prefer explicit, precise types.
- Resolve type errors rather than suppressing them. Use a narrowly scoped
  `# pyright: ignore[<rule>]` only when a suppression is genuinely necessary,
  with a comment explaining why.

Some ML dependencies (`segmentation-models-pytorch`) ship no type
stubs or `py.typed` marker, and no stub packages exist for them. Rather than relaxing
strict mode globally, the few unstubbed imports carry a narrowly scoped
`# pyright: ignore[reportMissingTypeStubs]` at the import line. Strict checking
(including `reportMissingTypeStubs`) otherwise stays fully on, so any *new* unstubbed
import surfaces immediately. Our own modules remain fully annotated.

## Formatting and Imports

Formatting and import ordering are owned by ruff. Do not hand-format or
manually reorder imports — run the formatter instead. Avoid settings that fight
the formatter.

## Layout

The project uses a `src` layout: importable code lives under `src/isic2018/`,
and tests live under `tests/`. The package is installed editable by `uv sync`,
so tests import it directly (no `sys.path` manipulation).

## Configuration (Hydra / YAML)

- Hydra configuration files live in the `configs/` directory at the repo root,
  grouped into one subdirectory per swappable component (`data/`, `model/`, `loss/`,
  `optimizer/`, `scheduler/`, `trainer/`, `logger/`, `callbacks/`, `transforms/`).
  They are **not** packaged into the wheel, so the `isic2018-crossval` /
  `isic2018-ensemble-test` console scripts are supported only from a repo checkout.
- Hydra run artifacts (`outputs/`, `multirun/`) are git-ignored.
- The `check-yaml` pre-commit hook validates YAML files. Standard Hydra configs
  pass with the default settings. If multi-document files or custom YAML tags
  are introduced later, the hook may need `args: [--unsafe]` or a targeted
  `exclude`.

## Pre-commit

Pre-commit runs ruff (lint + autofix and format) and YAML/whitespace hygiene
hooks. Hook revisions are pinned in `.pre-commit-config.yaml` and updated
deliberately (pre-commit runs hooks in isolated environments, independent of
`uv.lock`).

Install the git hook once after cloning:

```bash
uv run pre-commit install
```

## Running Checks Locally

```bash
uv sync                              # create/refresh the environment
uv run ruff check .                  # lint
uv run ruff format .                 # format (use --check in CI)
uv run pyright                       # strict type check
uv run pytest                        # tests
uv run pre-commit run --all-files    # all hooks
```
