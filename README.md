# paim4c

`paim4c` is an independent Python implementation of relativistic QTAIM scalar fields and basin analysis for four-component PySCF wave functions. It provides the modified-Dirac basin field, physical Dirac density, nonrelativistic density, analytic gradients, critical-point refinement, basin construction, population integration, and provenance-aware scientific artifacts.

The repository is self-contained: importing, testing, and using the package does not depend on a parent workspace, a private review dossier, the original PAIM4 source tree, or local copies of the papers. The companion papers and the original PAIM4 implementation are scientific comparison targets only.

> **Research status:** the scalar-field kernel has strong algebraic and numerical tests. General polyatomic separatrices and contract-converged heavy-element populations remain open work. See [Limitations](#limitations).

## Scientific basis

For pseudo-large component `Phi` and physical large and small components `Psi^L` and `Psi^S`, the canonical fields are

```text
phi_md          = 2 Re[(Psi^L)^dagger Phi] - Phi^dagger Phi
rho_dirac       = (Psi^L)^dagger Psi^L + (Psi^S)^dagger Psi^S
rho_schrodinger = Psi^dagger Psi
```

`phi_md` defines the gradient field used to construct modified-Dirac basins; `rho_dirac` is integrated for four-component populations. They are distinct fields and their critical points are refined independently. `phi_md` is real but not required to be positive.

The implementation uses Hartree atomic units. It makes the restricted kinetic balance convention explicit and supports either a physical small component or an unscaled derivative representation with the required `1 / (4 m^2 c^2)` density factor. Ambiguous defaults and the bare name `rho_md` are intentionally rejected.

The underlying papers are:

- Zapata-Escobar and Maldonado, *Relativistic definitions of atoms in molecules with the modified Dirac equation*, J. Chem. Phys. **163**, 024310 (2025), [DOI 10.1063/5.0268552](https://doi.org/10.1063/5.0268552).
- Zapata-Escobar and Maldonado, *Definitions of atoms in molecules with the modified Dirac equations*, J. Chem. Phys. **164**, 024114 (2026), [DOI 10.1063/5.0312045](https://doi.org/10.1063/5.0312045).

## Capabilities

- Four-component DHF execution through PySCF with gap-aware occupations and a balanced generalized eigensolver for scaled-speed-of-light calculations.
- Pointwise `phi_md`, `rho_dirac`, and `rho_schrodinger` evaluation on arbitrary coordinates, with analytic `phi_md` and `rho_dirac` gradients.
- A pure-NumPy weighted-spinor layer with explicit occupations, mass, light speed, and small-component conventions.
- On-grid and near-grid basin assignment with explicit plateau, nonfinite, and unresolved states instead of silent nearest-atom repair.
- Continuous analytic-gradient ascent with convergence diagnostics and unresolved-charge gates.
- One-dimensional and general three-dimensional critical-point refinement, including Hessians, eigenvalues, rank, signature, and uncertainties.
- Axisymmetric zero-flux separatrix tracing and surface-flux diagnostics for diatomics.
- Population recovery, domain, spacing, and partition uncertainty records.
- Checksummed wave-function provenance, checkpoint loading, NPZ fields, and high-precision Gaussian cube files with mandatory manifests.
- Explicit audit variants for comparison with formulas found in the external PAIM4 implementation.

## Installation

Python 3.11 or newer is required. PySCF must provide a wheel or build supported on the target platform.

From a fresh checkout:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Install optional groups as needed:

```bash
python -m pip install -e ".[test]"       # test suite
python -m pip install -e ".[studies]"    # Basis Set Exchange study
python -m pip install -e ".[dev]"        # all development tools
```

## Quick start

The following example runs an HCl DHF calculation, evaluates the two canonical four-component fields on an aligned cube, constructs modified-Dirac basins, and integrates the physical density:

```python
from pyscf import gto

from paim4c import basins, dhf, fields, grid, populations, raw_fields

mol = gto.M(
    atom="H 0 0 0; Cl 0 0 2.4086",
    basis="unc-cc-pvdz",
    unit="Bohr",
)
mf = dhf.run_dhf(mol, checkpoint="hcl.chk")

lattice = grid.CubeGrid.around(
    mol.atom_coords(),
    margin=6.5,
    spacing=0.14,
    align=mol.atom_coords()[0],
)
convention = raw_fields.SmallBasisConvention.PHYSICAL
evaluated = fields.dirac_fields(
    mf,
    lattice.points(),
    small_basis_convention=convention,
)
partition = basins.assign_basins(lattice, evaluated.phi_md)
report = populations.quadrature_populations(
    mol,
    lattice,
    partition,
    lambda points: fields.rho_dirac(
        mf,
        points,
        small_basis_convention=convention,
    ),
    mol.nelectron,
)
print(report.populations)
print(report.recovery_diagnostics)
```

This is an API example, not a population-convergence certificate. Production work must refine the domain, spacing, and partition method independently.

## Primary API

| Module or callable    | Purpose                                                   |
| --------------------- | --------------------------------------------------------- |
| `dhf.run_dhf`         | Run a provenance-stamped four-component DHF calculation   |
| `phi_md`              | Evaluate the modified-Dirac basin scalar                  |
| `rho_dirac`           | Evaluate the physical four-component density              |
| `rho_schrodinger`     | Evaluate a nonrelativistic density                        |
| `fields.dirac_fields` | Evaluate the canonical four-component field bundle        |
| `raw_fields`          | Evaluate fields from explicit spinors or density matrices |
| `basins`              | Construct grid, ascent, and diatomic surface partitions   |
| `critical_points`     | Refine scalar-field critical points and Hessians          |
| `populations`         | Integrate populations and construct uncertainty records   |
| `cube`                | Read and write checksummed cube-plus-manifest artifacts   |
| `provenance`          | Save and verify wave functions and field artifacts        |
| `audit_fields`        | Evaluate noncanonical variants for PAIM4 comparison only  |

### Continuous ascent

```python
report = populations.ascent_populations(
    mol,
    lambda points: fields.phi_md_gradient(mf, points),
    lambda points: fields.rho_dirac(
        mf,
        points,
        small_basis_convention=convention,
    ),
    mol.atom_coords(),
    mol.nelectron,
)
```

Each result records terminal statuses, unresolved electron weight, candidate nonnuclear attractors, and step/capture convergence. Unresolved trajectories remain unassigned; they are never silently mapped to the nearest atom.

### Provenance and archival fields

```python
from paim4c import cube, provenance

record = dhf.get_wavefunction_record(mf)
provenance.save_field_npz("phi_md.npz", record, phi_md=evaluated.phi_md)

cube.write_cube(
    "phi_md.cube",
    lattice,
    evaluated.phi_md,
    mol.atom_charges(),
    mol.atom_coords(),
    field_name="phi_md",
    record=evaluated.provenance,
    small_basis=evaluated.small_basis,
)
artifact = cube.read_cube(
    "phi_md.cube",
    expected_record=evaluated.provenance,
    expected_field_name="phi_md",
)
```

Checkpoint, NPZ, and cube readers verify scientific identity rather than accepting legacy files silently. Cube output consists of `field.cube` and a mandatory `field.cube.manifest.json` sidecar.

## Repository layout

- [`src/paim4c/`](src/paim4c/) contains the installable package.
- [`tests/`](tests/) contains [`unit`](tests/unit/) and [`integration`](tests/integration/) tests.
- [`.github/`](.github/) contains continuous-integration and tagged-delivery automation; see the [`workflow documentation`](.github/workflows/README.md).
- [`audit/`](audit/) contains the standalone PAIM4-formula audit and retained text results; see its [`README`](audit/README.md).
- [`studies/`](studies/) contains reproduction and convergence drivers; see its [`README`](studies/README.md) and retained [`NOTES`](studies/NOTES.md).
- [`pyproject.toml`](pyproject.toml) defines packaging, dependencies, and tool configuration.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) defines development and scientific review expectations.

Generated checkpoints, cubes, arrays, logs, results, environments, and caches are excluded by [`.gitignore`](.gitignore). Existing local artifacts may be kept for expensive reruns without becoming part of the repository.

## Tests and quality gates

Run the complete suite from the repository root:

```bash
python -m pytest
ruff check .
ruff format --check .
mdformat --check README.md CONTRIBUTING.md audit/*.md studies/*.md
mypy src
```

The restored reference environment passes 89 tests with Python 3.12, PySCF 2.14, NumPy 2.5, and SciPy. The suite includes analytic discriminators, finite-difference gradient convergence, explicit-mass and occupation tests, provenance tampering, cube precision/integrity checks, basin failure classes, surface flux, critical-point refinement, and population uncertainty gates.

Heavy molecular convergence studies are deliberately not part of routine CI.

GitHub Actions runs these gates on Python 3.11 and 3.12 for every push to `main` and every pull request. A separate tagged-delivery workflow builds and validates the source distribution and wheel, retains them as workflow artifacts, and attaches them to a GitHub Release. Tagged delivery is blocked until a `LICENSE` file exists; it does not publish to PyPI. See [`.github/workflows/README.md`](.github/workflows/README.md).

## Limitations

- The electronic-structure driver is DHF/HF. Correlated wave functions and a general relativistic DFT workflow are not implemented.
- `phi_md` is indefinite. Basin algorithms must handle negative regions, stationary plateaus, and nonnuclear attractors explicitly.
- The continuum zero-flux surface constructor is specialized to diatomics; general polyatomic separatrices are not implemented.
- HCl and HI population studies currently fail the strict D6 numerical target: conservative hydrogen-population uncertainties are approximately `5.22e-3 e` and `1.52e-2 e`.
- HAt has not been released as a validated production calculation.
- Cube lattices are axis-aligned. Skew Gaussian cube axes are rejected.
- Typed archival writing for `rho_schrodinger` awaits a dedicated nonrelativistic provenance record; a DHF record is not reused incorrectly.
- Results depend on geometry, basis, SCF state, field convention, domain, quadrature, and partition convergence. Near-exact charge recovery alone is not evidence of a correct basin partition.
- The external PAIM4 audit is tied to the stated source revision and does not certify other versions of that software.

## Roadmap

1. Add nonrelativistic-limit regression gates across multiple values of `c`.
2. Expose and test solver conditioning diagnostics for difficult 4c systems.
3. Complete public PySCF-facing type annotations and enable strict MyPy.
4. Reduce population quadrature and partition uncertainty below the D6 target.
5. Generalize separatrix construction and population integration to polyatomic molecules.
6. Add a typed nonrelativistic provenance record and archival `rho_schrodinger` cubes.
7. Validate heavier systems only after the population gates pass.
8. Select a software license and define the PyPI trusted-publishing policy.

## Citation and attribution

If this package contributes to published work, cite both companion papers listed under [Scientific basis](#scientific-basis), PySCF, and the eventual software release DOI. The independent implementation is not affiliated with the paper authors and does not redistribute the original PAIM4 source.

## License

No software license has been selected yet. Until a `LICENSE` file is added, copyright law reserves reuse and redistribution rights. Choose and add a license before making the repository public or inviting third-party reuse.
