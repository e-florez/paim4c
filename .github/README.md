# GitHub automation

This directory contains repository automation for GitHub. The workflows under [`workflows/`](workflows/) validate every proposed change and construct tagged release artifacts.

No workflow publishes to PyPI or uses a long-lived deployment credential. Tagged delivery is intentionally blocked until the repository contains a `LICENSE` file.
