# isic2018

ISIC 2018 skin-lesion project.

## Getting started

This project uses [uv](https://docs.astral.sh/uv/) for environment and
dependency management.

```bash
uv sync                    # create the virtual environment and install deps
uv run pre-commit install  # enable git pre-commit hooks
```

## Common commands

```bash
uv run ruff check .                  # lint
uv run ruff format .                 # format
uv run pyright                       # strict type check
uv run pytest                        # run tests
uv run pre-commit run --all-files    # run all pre-commit hooks
```

See [docs/coding-standards.md](docs/coding-standards.md) for project
conventions.
