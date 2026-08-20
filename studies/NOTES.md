# Study notes

## Basin-method accuracy (HCl/unc-cc-pvdz, DHF, phi^MD basins)

A grid-free referee was built to adjudicate the grid methods: analytic steepest-ascent tracing (`basins.assign_by_ascent`) on the Becke quadrature nodes, using exact wave-function gradients of phi^MD (`fields.phi_md_gradient`, verified against finite differences to 2e-9). Converged reference: **H = 0.7336 (level-3 quadrature), 0.7325 (level-5), i.e. 0.733(1) e**; step-size converged at 0.04 Bohr. Near-exact recovery is normalization evidence by construction, not a partition-accuracy diagnostic.

H-basin population by method:

| cube spacing | on-grid | near-grid |
| ------------ | ------- | --------- |
| 0.20         | 0.7186  | 0.7152    |
| 0.14         | 0.7182  | 0.7559    |
| 0.10         | 0.7133  | 0.7451    |
| 0.07         | 0.7187  | 0.7381    |
| reference    | —       | 0.733(1)  |

Corrected interpretation (supersedes the earlier reading of the T2 study): the on-grid method's stability across spacings is a **persistent lattice bias** (-0.015 e here — it funnels far-tail H-side density into the heavy atom), not accuracy. The near-grid method (`assign_basins_neargrid`, TSH 2009 with ascent enforcement) converges toward the reference roughly linearly in the spacing.

**Provisional comparator: `populations.ascent_populations`** — analytic ascent partition of the quadrature nodes; no lattice, near-exact normalization to quadrature accuracy, and fast (4 s for HCl at level 3). Cubes remain the route for visualization and MultiWFN interop. Caveat: attractors must be supplied (nuclei here); systems with non-nuclear attractors need those located first.

## TASK-08 uncertainty result

The contract-strength study in `task08_population_validation.py` separates surface spacing, domain, quadrature, and independent-partition effects. Both HCl and HI pass surface-flux, radial-spacing, domain-expansion, and symmetric recovery checks, but fail D6:

| system | H population (e) | u_domain | u_spacing | u_partition |    total |
| ------ | ---------------: | -------: | --------: | ----------: | -------: |
| HCl    |         0.733953 | 0.000020 |  0.003761 |    0.001440 | 0.005221 |
| HI     |         1.175365 | 0.000011 |  0.006964 |    0.008233 | 0.015208 |

HCl is consistent with `0.733(1) e` only because the measured budget covers it; this is not a `1e-4*N` validation. HI's fixed-capture ascent step is now converged: changing `0.02 -> 0.01` Bohr changes H by `1.49e-11 e`. Halving the capture radius to 0.0625 Bohr was independently rejected by the field reality gate (`9.09e-13 > 5e-13` normalized imaginary gradient residual). Higher quadrature levels remain oscillatory; recovery does not hide that failure.

## T2 grid convergence (raw log: `t2_results.txt`)

Recovery is pinned at 1.000000 by the quadrature at every spacing; per-basin on-grid values oscillate ~5 me for the reason above.

## HI / dyall-cv3z reproduction (completed)

BSE provides the paper's exact basis family (`dyall-cv3z`). Uncontracted HI: scalar nao = 223, n2c = 446. SCF energies: E(c0) = -7116.61257941 (chk `hi_cv3z_c0.chk`), E(15c0) = -6919.39156492 (chk `hi_cv3z_15c0.chk`). Geometry assumed r_e = 3.041 Bohr (the paper states none). Raw logs: `hi_cv3z_repro.log`, `hi_cv3z_repro_v2.log`.

H-basin population (rho^D over phi^MD basins):

| method                | c = c0    | c = 15c0  | shift      |
| --------------------- | --------- | --------- | ---------- |
| on-grid (0.12 cube)   | 1.089     | 1.116     | -0.027     |
| near-grid (0.12 cube) | 1.138     | 1.157     | -0.020     |
| **ascent (primary)**  | **1.126** | **1.167** | **-0.040** |
| paper (Table I)       | 1.121     | 1.163     | -0.042     |

Findings:

- The ascent method reproduces the paper's H populations to +-0.005 e and the relativistic shift to 0.002 e, with an assumed geometry, an independent basis source, and a different integrator.
- The iodine "discrepancy" is the paper's own grid deficit: our totals are exactly 54.000, theirs sum to 53.937 (c0) / 53.956 (15c0); adding their missing charge to their I value reproduces ours (52.816 + 0.063 = 52.879 vs our 52.874). The paper's unrecovered ~0.1% charge sits almost entirely in the heavy-atom core, as the dossier suspected (F15/F18).
- On-grid's -0.03/-0.05 e deficits confirm the lattice-bias diagnosis at Z = 53.
