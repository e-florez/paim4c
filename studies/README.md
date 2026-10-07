# Reproduction and convergence studies

This directory contains computational studies that are too expensive or too specialized for the normal test suite. The scripts use only the installed `paim4c` package and public third-party dependencies. By default, newly generated TASK-07 and TASK-08 data are written below `studies/results/`, which is ignored by Git.

## Scripts

- [`t2_grid_convergence.py`](t2_grid_convergence.py) compares on-grid, near-grid, and analytic-ascent basin populations as cube spacing changes.
- [`hi_cv3z_reproduce.py`](hi_cv3z_reproduce.py) evaluates the published HI row with an uncontracted dyall-cv3z basis obtained through Basis Set Exchange. The optional `--nr` leg uses `15 c0`.
- [`task07_pr13.py`](task07_pr13.py) refines critical points, measures the PAIM4-formula displacement, traces the HCl zero-flux surface, and compares population partitions for HCl, HBr, and HI.
- [`task08_population_validation.py`](task08_population_validation.py) evaluates domain, spacing, quadrature, and partition uncertainties for HCl and HI.
- [`task09_ring_cage_reference.py`](task09_ring_cage_reference.py) locates every `rho_dirac` and `phi_md` critical point of cyclopropane and P4, and of analytic promolecules, by a gradient sign-change scan and independent Newton refinement, as a reference for ring and cage critical points. It writes JSON and a run log to `--output`, by default `studies/results/task09_ring_cage_reference/`, which is ignored by Git.
- [`NOTES.md`](NOTES.md) records the retained numerical interpretation and known nonconvergence.

## Installation

The HI dyall-cv3z reproduction additionally needs Basis Set Exchange:

```bash
python -m pip install -e ".[studies]"
```

## Typical commands

Run these from the repository root:

```bash
python studies/t2_grid_convergence.py
python studies/hi_cv3z_reproduce.py
python studies/hi_cv3z_reproduce.py --nr
python studies/task07_pr13.py HCl
python studies/task07_pr13.py HCl HBr HI
python studies/task08_population_validation.py HCl
```

TASK-08 consumes TASK-07 results from `studies/results/task07_pr13/` by default and writes to `studies/results/task08_population/`. Both scripts accept explicit `--input` or `--output` paths where applicable.

## Retained local artifacts

Checkpoints, NPZ field arrays, and logs may exist in a working copy to avoid repeating costly SCF and field evaluations. They are intentionally ignored by Git and are not required to import, test, or use the package. The scripts validate typed provenance before reusing compatible artifacts and regenerate legacy or incompatible files explicitly.

## Scientific status

The retained HCl and HI population studies do not satisfy the strict D6 population-convergence target. Their conservative hydrogen-population uncertainties are approximately `5.22e-3 e` and `1.52e-2 e`, respectively. Near-exact total-charge recovery is normalization evidence, not proof of a correct partition. The axisymmetric zero-flux surface is limited to diatomics, and no HAt production result is validated.
