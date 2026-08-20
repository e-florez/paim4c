# Workflows

## Continuous integration

[`ci.yml`](ci.yml) runs on pushes and pull requests. It tests the supported Python versions, checks Markdown with `mdformat --wrap=no --number`, runs Ruff and MyPy, executes the full test suite, and verifies that the source distribution and wheel can be built.

## Tagged delivery

[`release.yml`](release.yml) runs for tags matching `v*`. It requires a `LICENSE`, builds and validates the source distribution and wheel, uploads an immutable workflow artifact, and attaches both files to a GitHub Release.

The delivery workflow does not publish to PyPI. Add a trusted-publishing job only after the package name, license, release policy, and PyPI project ownership are settled.
