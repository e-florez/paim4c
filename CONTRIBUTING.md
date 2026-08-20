# Contributing

`paim4c` is research software. Changes to equations, conventions, numerical tolerances, provenance records, or population gates need both a scientific argument and a test that fails for the incorrect alternative.

## Development setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

PySCF must support the platform and Python version used by the environment.

## Checks

Run the complete local gate before submitting a change:

```bash
python -m pytest
ruff check .
ruff format --check .
mdformat --check README.md CONTRIBUTING.md audit/*.md studies/*.md
mypy src
```

GitHub Actions repeats these gates on Python 3.11 and 3.12. Version tags also trigger a guarded package-build and GitHub Release workflow; releases require a `LICENSE` and are not published to PyPI.

Some heavy-element studies are intentionally excluded from the normal test suite. Their scripts and numerical limitations are documented in [`studies/README.md`](studies/README.md).

## Scientific changes

For any change affecting a scalar field or gradient:

1. state the equation and units;
2. state the small-component convention and all scale factors;
3. add a deliberately wrong implementation or analytic discriminator;
4. compare against an independent route, not merely the edited function;
5. retain explicit uncertainty, failure, and provenance information.

Do not weaken a field-reality, finite-value, charge-recovery, zero-flux, or provenance gate to make a calculation pass. Record the failed calculation and fix its cause.

## Generated files

Virtual environments, caches, checkpoints, cubes, NPZ files, logs, and `studies/results/` are ignored by Git. They may remain in a working directory, but should not be committed. Small text audit outputs under `audit/` are intentional reference results.
