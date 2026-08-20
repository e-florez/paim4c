# PAIM4 formula audit

This directory contains an independent numerical comparison between the canonical fields implemented by `paim4c` and two formulas observed in the original PAIM4 implementation. PAIM4 itself is external software: its source, executables, build products, and input files are not bundled or required.

## Contents

- [`audit_paim4.py`](audit_paim4.py) evaluates the canonical and comparison formulas on PySCF wave functions.
- [`audit_hcl.txt`](audit_hcl.txt) is the retained HCl output.
- [`audit_hcl_hbr.txt`](audit_hcl_hbr.txt) is the retained HCl/HBr output.
- [`audit_hi_sto3g.txt`](audit_hi_sto3g.txt) is the retained HI output.

The comparison formulas reproduce two implementation choices identified in the external `pcube_md.f90` source at revision `57f0a90`:

1. a noncanonical block combination for the modified-Dirac basin scalar;
2. omission of the spin cross term from the small-component density.

The code labels these variants `phi_paim4` and `rho_ss_nospin`. They are audit quantities and are deliberately excluded from the primary `DiracFields` API.

## Running the audit

Install the project with its test dependencies, then run from the repository root:

```bash
python audit/audit_paim4.py
python audit/audit_paim4.py --with-hbr
```

The script performs new DHF calculations, so runtime depends strongly on the system, basis, PySCF build, and available linear-algebra libraries.

## Scope

The retained text files are regression evidence, not universal reference data. They cover selected molecules and basis sets and do not establish population convergence for arbitrary systems. The original PAIM4 program is not executed by this repository, and no result here should be interpreted as an audit of versions other than the stated external revision.
