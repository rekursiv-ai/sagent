# Contributing to sagent

Thanks for helping improve sagent.

## Why this file exists

sagent accepts public changes through a generated public repository while the source tree stays canonical. Contributors need to know how to validate changes locally and which branches are safe to edit.

## Development setup

Requires Python 3.12 and uv.

```bash
uv sync --all-groups
uv run pytest
```

Before opening a pull request, run:

```bash
uv sync --all-groups
uv run ruff check --no-fix --no-cache .
uv run ruff format --check --no-cache .
uv run codespell .
uv run ty check
uv run basedpyright sagent
uv run pytest
uv run python -c "import sagent"
uv build
```

### Docker Compose smoke test

Run this when changing the Docker build, Compose configuration, or CLI
packaging. It checks the installed entry point without provider credentials.

```bash
docker compose -p sagent-smoke build
docker compose -p sagent-smoke run --rm -T --no-deps sagent --help
docker compose -p sagent-smoke down --volumes
```

## Public contribution flow

The public repository is synchronized with the canonical source tree. Public
changes should be made on normal contributor branches. After validation, the
sync workflow imports accepted changes back to the source repository for review.

Do not edit generated `sagent/export/*` branches directly.

## Pull request expectations

- Keep changes focused.
- Include tests for behavior changes.
- Update README or docs when public behavior changes.
- Do not include secrets, private credentials, generated caches, or local environment files.
