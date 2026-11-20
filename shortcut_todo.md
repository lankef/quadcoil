# shortcut branch roadmap

Special convex solvers for narrow problem classes. Generic AugLag/IPM/SLSQP remain the default when classification returns `None`. Special detection overrides `smoothing` and `merge_constraints`.

## 1. Architecture and routing — done

- `solvers/special/` package: `classify`, `qcqp_one`, `socp_no_slack`, `ipm_conic`, `qp_cpu`
- `classify_problem` detects `qcqp_one` then `qp` (static args; runs at trace time)
- Special path lives inside jitted `_quadcoil_pure` via static `enable_special`
- `adjoint_mode='special'` for `qcqp_one`; `adjoint_mode='special_conic'` for multi-constraint QP
- Focused classify + routing tests in `tests/test_special_classify.py`

## 2. Support for `qcqp_one` — done

- No separate canonicalize step: `solve_qcqp_one(f, g, x_init, ...)` materializes \(H,b,c\) once, rescales `g`, simultaneous-diagonalizes via Cholesky of \(H_f + s H_g\), closed-form \(y(\lambda)\), safeguarded Newton + bisection
- Fully jittable: integer `status_code` (0 unconstrained / 1 active / 2 infeasible), fixed-shape `fin_z=(1,)`, no Python `bool()` branches
- `quadcoil()` maps concrete `status_code` → `status` string via per-class tables (`SPECIAL_STATUS`)
- End-to-end tests in `tests/test_qcqp_one.py` (cases, gradients vs generic unconstrained, no-recompile on `constraint_value`)

## 3. Support for QP (no `linear_slack`) — done

- `classify_problem` returns `'qp'` for quadratic/linear objectives + linear `<=`/`>=` constraints
- `socp_no_slack.canonicalize_qp` materialises `(P, q, G, h[, A, b])`
- `ipm_conic.solve_conic_ipm`: speed-oriented Mehrotra for orthant (QP) and SOCP branches
- **Default QP backend is `special_backend='ipm_conic'`** (alias `'ipm'`). Clarabel is opt-in via `special_backend='clarabel'`
- `qp_cpu.solve_conic_clarabel`: Clarabel via `jax.pure_callback` (optional FFI scaffold in `ffi/clarabel/`)
- `adjoint_mode='special_conic'` for the QP adjoint (no scalar-`g` reshape)
- Generic `ipm.py` fixed (F1–F7): full Mehrotra, no m×m solves, infeasible starts, Cholesky inertia correction
- Tests: `test_ipm`, `test_ipm_conic`, `test_qp_cpu`

## 4. Support for SOCP (linear + quadratic `<=`, no slack) — done

- `classify_problem` returns `'socp'` for quadratic/linear objectives with
  linear `<=`/`>=` plus at least one convex quadratic `<=` constraint
- `canonicalize_socp` rewrites each scalar quadratic as a rotated SOC of
  size `n+2`; dual map `λ = z₀ + z_last` for the adjoint
- Routed through `ipm_conic` SOCP branch (`adjoint_mode='special_conic'`)
- Hardened SOCP IPM: Lorentz step-to-boundary quadratic, corrector cent
  sign, Ruiz SOC max-equalization
- Tests: `test_socp`, extended `test_ipm_conic` / `test_special_classify`
- Benchmark: `scratch_qp/bench_regcoil_socp.py` (filament REGCOIL)

## 4b. Slack QP / SOCP (`linear_slack` / `quadratic_slack`) — done

- `classify_problem` accepts `linear_slack` / `quadratic_slack`; `problem_has_slack` forces
  `smoothing='slack'` (else `None`) and `merge_constraints=False` on the special path
- `socp_slack.canonicalize_conic_slack`: structured `x=(φ,t)`, Phi-only Jacobians,
  analytic slack columns (`slack_idx` / `slack_coef`); L1 uses a **linear** cost on `t`
- `ipm_conic`: orthant path with diagonal `t`-elimination; SOC+slack keeps orthant
  structured and adds NT SOC blocks on `φ` only (no dense `m×n_t` for L1)
- Clarabel: densify → `solve_conic_clarabel` (`special_backend='clarabel'`, CPU)
- Routing: exact via `special_backend`; with `value_only=False`, gradients follow
  `kkt_mode`: `'exact'` (slack-problem adjoint), `'approx'` (default; approx-problem
  adjoint at exact `Φ` with lstsq duals), or `'polish'` (re-solve with user `solver`,
  `'ipm'` or `'auglag-lbfgs'`, on `smoothing='approx'` from exact `Φ`)
- Tests: `tests/test_socp_slack.py` (incl. Clarabel skip-if-missing + AugLag polish)
- Benchmark: `scratch_qp/bench_dipole_l1.py` (see §5 dipole L1)

## 5. Performance testing, new tests, and green suite — mostly done

Done:
- Special vs AugLag (`enable_special=False`) on CPU and GPU for `qcqp_one`
- Topology QP CPU/GPU summary (below); scripts/JSON under `scratch_qp/`
- REGCOIL SOCP CPU/GPU summary (below); `scratch_qp/bench_regcoil_socp.py`
- Unit tests: `test_qcqp_one`, `test_special_classify`, `test_ipm`, `test_ipm_conic`, `test_qp_cpu`, `test_socp` green
- Fixed `abs_lse` scale (was sharpened by `log(2N)`); `approx` L1 / L∞ objective values shift by up to `O(eps)`

### Topology QP benchmark

From `docs/examples/filament.ipynb` §2.2 (li383 modular-coil topology constraint):

| Item | Value |
|------|--------|
| Plasma | li383 (`docs/examples/data/surfaces.json`) |
| Net poloidal current \(G\) | `1.1884578094260072e7` A |
| Objective | `f_B` |
| Constraint | `K_theta >= 0` pointwise (`constraint_type` from `sign(G)`) |
| `constraint_value` / `constraint_unit` | `[0.]` / `(None,)` |
| Fourier resolution | `mpol = ntor = 6` (stellarator symmetry ⇒ \(n = 84\) dofs) |
| Quadrature | default → \(m = 32 \times 34 = 1088\) inequality rows |
| Slack variables | none (pure QP when `smoothing=None`) |
| Initialization | zeros (`phi_init_with_nescoil=False`) |
| Metrics | `f_B`, pointwise `min K_theta`, warm solve time |

**Smoothing.** Special path always forces `smoothing=None` (exact pointwise QP). Generic AugLag / IPM were also run with `smoothing='approx'`, `lse_epsilon=1e-1` (single LSE constraint — different math, same engineering goal).

**Hardware.** Intel i7-14700 (CPU), NVIDIA GeForce RTX 4060 (GPU). Warm time = median of 5 runs after one cold compile (`value_only=True`).

| Solver | f_B (CPU) | min K_θ (CPU) | warm CPU [s] | f_B (GPU) | min K_θ (GPU) | warm GPU [s] | GPU/CPU |
|--------|----------:|--------------:|-------------:|----------:|--------------:|-------------:|--------:|
| Clarabel (`special_backend='clarabel'`) | 4.891611e-02 | +3.34e-02 | 1.9606 | — | — | — | CPU-only |
| `ipm_conic` (default QP) | 4.891611e-02 | +8.87e-02 | 1.6874 | 4.891611e-02 | +8.87e-02 | 0.2716 | 6.21× |
| Generic IPM, `smoothing=None` | 4.891612e-02 | +8.29e-01 | 3.6085 | 4.891612e-02 | +8.29e-01 | 0.2841 | 12.70× |
| AugLag, `smoothing=None` | 6.511655e-02 | −1.34e+01 | 9.1556 | 5.773294e-02 | −5.24e+01 | 2.0295 | 4.51× |
| Generic IPM, `smoothing=approx` | 5.263522e-02 | +5.89e+05 | 1.7998 | 5.004735e-02 | −5.35e+05 | 0.6085 | 2.96× |
| AugLag, `smoothing=approx` | 5.264011e-02 | +5.92e+05 | 14.1018 | 5.264059e-02 | +5.89e+05 | 2.0068 | 7.03× |

Takeaways:
- Exact-QP trio (Clarabel, `ipm_conic`, generic IPM/`None`) agree on `f_B ≈ 4.891611e-02` and are pointwise feasible
- `approx` designs land near `f_B ≈ 5.26e-02` (~8% higher); IPM/`approx` on GPU was not pointwise-feasible here
- AugLag/`None` still does not finish cleanly (hard outer `Δx` / budget); CPU and GPU leave `min K_θ` negative
- GPU warm `ipm_conic` ~6× vs CPU; summaries: `scratch_qp/summary_cpu_gpu.{json,md}`

Reproduce:
```bash
BENCH_PLATFORM=cpu JAX_PLATFORMS=cpu python scratch_qp/bench_cpu_gpu_summary.py
BENCH_PLATFORM=cuda JAX_PLATFORMS=cuda python scratch_qp/bench_cpu_gpu_summary.py
JAX_PLATFORMS=cpu python scratch_qp/bench_topology.py
```

### REGCOIL SOCP benchmark

From `docs/examples/filament.ipynb` constrained REGCOIL (minimize `f_K` s.t. `K_theta` topology + `f_B <= f_B_target`). Script: `scratch_qp/bench_regcoil_socp.py`; merged table also in `scratch_qp/summary_regcoil.md`.

| Item | Value |
|------|--------|
| Plasma | li383 (`docs/examples/data/surfaces.json`) |
| Net poloidal current \(G\) | `1.1884578094260072e7` A |
| Objective | `f_K` (unit = topology `f_K_ref`) |
| Constraints | `K_theta >= 0` pointwise; `f_B <= f_B_target` |
| Targets (from topology approx) | `f_B_topo=5.262037e-02`, `f_B_target=1.052407e-01`, `f_K_ref=9.263001e+13` |
| Fourier resolution | `mpol = ntor = 6` |
| Special class | `'socp'` (`ipm_conic`); generic rows use `enable_special=False` |
| Init | cold = zeros; warm = NESCOIL; `ipm_conic` init n/a (CVXOPT-style start) |
| Metrics | `f_K`, `f_B`, `f_B/target`, pointwise `min K_theta`, cold + warm time |

**Smoothing.** Special path forces `smoothing=None`. Generic AugLag / IPM also run with `smoothing='approx'`, `lse_epsilon=1e-1` (different math, same engineering comparison).

**Hardware.** Intel i7-14700 (CPU), NVIDIA GeForce RTX 4060 (GPU). Warm time = median of 3 runs after one cold compile (`value_only=True`).

| Device | Algorithm | Smoothing | Init | Status | niter | f_K | f_B | f_B/target | min K_θ | cold [s] | warm [s] |
|--------|-----------|-----------|------|--------|------:|----:|----:|----------:|--------:|---------:|---------:|
| cpu | ipm_conic | special | n/a | solved | 20 | 6.108772e+13 | 1.052407e-01 | 1.0000 | 3.0859e-02 | 5.814 | 2.416 |
| cpu | ipm | None | cold | solved | 9 | 6.108772e+13 | 1.052407e-01 | 1.0000 | 1.3653e-02 | 7.818 | 2.541 |
| cpu | ipm | None | warm | solved | 16 | 6.108772e+13 | 1.052407e-01 | 1.0000 | 1.5579e-02 | 6.565 | 2.044 |
| cpu | auglag | None | cold | not_converged | 848 | 6.108653e+13 | 1.052500e-01 | 1.0001 | −5.2148e+01 | 12.418 | 7.658 |
| cpu | auglag | None | warm | not_converged | 1104 | 6.108815e+13 | 1.052408e-01 | 1.0000 | −9.5639e-02 | 14.958 | 9.802 |
| cpu | ipm | approx | cold | solved | 7 | 6.109011e+13 | 1.052407e-01 | 1.0000 | 1.6787e+05 | 4.586 | 0.990 |
| cpu | ipm | approx | warm | solved | 11 | 6.109011e+13 | 1.052407e-01 | 1.0000 | 1.6787e+05 | 5.528 | 0.570 |
| cpu | auglag | approx | cold | not_converged | 1638 | 6.109035e+13 | 1.052408e-01 | 1.0000 | 1.6555e+05 | 17.650 | 12.009 |
| cpu | auglag | approx | warm | not_converged | 1405 | 6.109021e+13 | 1.052430e-01 | 1.0000 | 1.6641e+05 | 15.742 | 9.063 |
| cuda | ipm_conic | special | n/a | solved | 20 | 6.108772e+13 | 1.052407e-01 | 1.0000 | 3.0859e-02 | 8.569 | 0.269 |
| cuda | ipm | None | cold | solved | 9 | 6.108772e+13 | 1.052407e-01 | 1.0000 | 1.3653e-02 | 7.531 | 0.302 |
| cuda | ipm | None | warm | solved | 16 | 6.108772e+13 | 1.052407e-01 | 1.0000 | 1.5579e-02 | 7.794 | 0.334 |
| cuda | auglag | None | cold | not_converged | 845 | 6.108786e+13 | 1.052443e-01 | 1.0000 | −1.1433e+01 | 10.667 | 1.476 |
| cuda | auglag | None | warm | not_converged | 1149 | 6.108854e+13 | 1.052406e-01 | 1.0000 | −3.9348e-02 | 11.575 | 2.218 |
| cuda | ipm | approx | cold | solved | 7 | 6.109011e+13 | 1.052407e-01 | 1.0000 | 1.6787e+05 | 7.381 | 0.284 |
| cuda | ipm | approx | warm | max_iterations | 100 | 3.136819e+19 | 9.377723e+01 | 891.0735 | −3.0941e+10 | 8.322 | 0.895 |
| cuda | auglag | approx | cold | not_converged | 2008 | 6.108894e+13 | 1.052468e-01 | 1.0001 | 1.6772e+05 | 11.969 | 2.603 |
| cuda | auglag | approx | warm | not_converged | 1279 | 6.110081e+13 | 1.051892e-01 | 0.9995 | 1.6770e+05 | 11.423 | 1.648 |

Takeaways:
- Exact trio (`ipm_conic`, IPM/`None` cold & warm) agree on `f_K ≈ 6.108772e+13`, `f_B/target = 1`, and are pointwise feasible
- GPU warm speedup for `ipm_conic`: 2.416 s → 0.269 s (~9×)
- IPM/`approx`/cold matches exact `f_B`/`f_K` closely; CPU IPM/`approx`/warm now solves (was diverging); CUDA IPM/`approx`/warm still diverges
- AugLag often reaches similar `f_B` but stays `not_converged` / not always pointwise feasible within the budget

Reproduce:
```bash
BENCH_PLATFORM=cpu python scratch_qp/bench_regcoil_socp.py
BENCH_PLATFORM=cuda python scratch_qp/bench_regcoil_socp.py   # use a CUDA jax env
python scratch_qp/merge_regcoil_summary.py
```

### Dipole L1 slack SOCP benchmark

From `docs/examples/dipole_density.ipynb` (minimize `f_l1_Phi` s.t. `f_B`, `f_max_Phi`).
Script: `scratch_qp/bench_dipole_l1.py`.

| Item | Value |
|------|--------|
| Plasma | li383 (`docs/examples/data/surfaces.json`) |
| Separation | `0.1` m |
| Objective | `f_l1_Phi` (unit from REGCOIL-like init) |
| Constraints | `f_B <= f_B_target`, `f_max_Phi <= f_Phi_ctrl` |
| Fourier | `mpol = ntor = 4` |
| Special class | `'socp'` with structured slack `t`-elim; Clarabel densifies on CPU |
| Rows | `ipm_conic`/`clarabel` exact + polish via `solver`; generic approx × {cold, NESCOIL, exact-warm} |

**Targets** (from `scratch_qp/dipole_l1_targets.json`):

- `f_B_target` = `2.672433e-02`
- `f_Phi_ctrl` = `3.103870e+05`
- `unit_l1` = `2.815199e+06`

Feasibility: `f_B/tgt ≤ 1` and `f_Phi/ctrl ≤ 1`.

**Hardware.** CPU `TFRT_CPU_0` (`desc` env, Clarabel 0.11.1); GPU `cuda:0` (RTX 4060; Clarabel skipped). Warm = median of 3 after one cold compile.

**Grad check** (CPU, `ipm_conic`, `polish=False` (now `kkt_mode='exact'`), metric `f_l1_Phi`): status `solved_inaccurate` (niter 50); central FD on 3 plasma dofs → `max_rel_err ≈ 0.690` (signs agree; inaccurate KKT duals).

| Device | algo | init | warm [s] | status | f_l1_Phi | f_B | f_B/tgt | f_max_Phi | f_Phi/ctrl |
|--------|------|------|---------:|--------|---------:|----:|--------:|----------:|-----------:|
| cpu | ipm_conic | exact | 1.440 | solved_inaccurate | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cpu | ipm_conic | polish_ipm | 4.833 | solved | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cpu | ipm_conic | polish_auglag | 11.426 | not_converged | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cpu | clarabel | exact | 0.675 | solved | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cpu | clarabel | polish_ipm | 3.658 | max_iterations | 3.8076e+12 | 5.0409e+10 | ≫1 | 2.2821e+11 | ≫1 |
| cpu | clarabel | polish_auglag | 4.708 | not_converged | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cpu | ipm | cold | 1.625 | max_iterations | 2.4283e+06 | 4.1098e-02 | 1.5379 | 2.7533e+05 | 0.8871 |
| cpu | ipm | warm_nescoil | 0.968 | max_iterations | 9.8672e+07 | 8.0257e+01 | 3003 | 8.9178e+06 | 28.73 |
| cpu | auglag | cold | 3.884 | not_converged | 2.0915e+06 | 2.6727e-02 | 1.0001 | 2.9424e+05 | 0.9480 |
| cpu | auglag | warm_nescoil | 3.092 | not_converged | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9424e+05 | 0.9480 |
| cpu | ipm | warm_exact | 1.317 | solved | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cpu | auglag | warm_exact | 3.377 | not_converged | 2.0915e+06 | 2.6725e-02 | 1.0000 | 2.9424e+05 | 0.9480 |
| cuda | ipm_conic | exact | 0.325 | solved_inaccurate | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cuda | ipm_conic | polish_ipm | 2.206 | solved | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cuda | ipm_conic | polish_auglag | 2.831 | not_converged | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cuda | ipm | cold | 0.604 | max_iterations | 2.4283e+06 | 4.1098e-02 | 1.5379 | 2.7533e+05 | 0.8871 |
| cuda | ipm | warm_nescoil | 0.437 | max_iterations | 4.6802e+13 | 9.7410e+12 | ≫1 | 3.0495e+12 | ≫1 |
| cuda | auglag | cold | 0.637 | not_converged | 2.0915e+06 | 2.6725e-02 | 1.0000 | 2.9424e+05 | 0.9480 |
| cuda | auglag | warm_nescoil | 0.601 | not_converged | 2.0915e+06 | 2.6725e-02 | 1.0000 | 2.9424e+05 | 0.9480 |
| cuda | ipm | warm_exact | 0.234 | solved | 2.0915e+06 | 2.6724e-02 | 1.0000 | 2.9425e+05 | 0.9480 |
| cuda | auglag | warm_exact | 0.519 | not_converged | 2.0916e+06 | 2.6723e-02 | 1.0000 | 2.9425e+05 | 0.9480 |

Takeaways:
- Clarabel exact matches `ipm_conic` objective/feasibility and is faster on warm CPU (0.68 s vs 1.44 s); status `solved` at 18 iters
- `ipm_conic`→IPM polish now reports `solved` (niter 3) and stays feasible; Clarabel→IPM polish still diverges
- AugLag polish (hot-start `c_init=100` + lstsq duals) stays feasible but `not_converged` (hard `Δx`); Clarabel→AugLag polish warm ~4.7 s
- Exact special remains the most reliable path; GPU warm exact ~4.4× vs CPU
- Summaries: `scratch_qp/summary_dipole_l1_{cpu,cuda}.{json,md}`

Reproduce:
```bash
BENCH_PLATFORM=cpu PYTHONPATH=src /scratch/miniconda3/envs/desc/bin/python scratch_qp/bench_dipole_l1.py
BENCH_PLATFORM=cuda PYTHONPATH=src /scratch/miniconda3/envs/desc/bin/python scratch_qp/bench_dipole_l1.py
```

Still open:
- Cleaning up signature: smoothing does not make sense any more. In any given solve mutliple smoothing is used.
- Maybe other arguments can be grouped together. 
- Broader suite green (full `unittest discover`)
- Complete Clarabel.cpp FFI handler body (scaffold in `ffi/clarabel/` is a stub)
- Why Clarabel→IPM approx polish diverges (AugLag polish from same Φ is fine)
- Tighten conic `maxiter` / dual quality so `kkt_mode='exact'` FD grads agree (current `max_rel_err≈0.69`)
