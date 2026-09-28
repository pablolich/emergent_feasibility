# RandomZooHOI

Numerical pipeline for to reproduce the paper 'Emergent feasibility in random ecosystems with higher-order interactions'. For `n` species at interaction order `d`,
the equilibrium equations are polynomial systems of total degree `d` in `n`
variables; under a specific Gaussian variance schedule on the coefficients
they coincide exactly with the Kostlan–Shub–Smale (KSS) ensemble of random
polynomial systems. This repository samples GLV+HOI coefficient tensors,
hands them to a homotopy-continuation solver
([HomotopyContinuation.jl](https://www.juliahomotopycontinuation.org/)),
classifies the resulting equilibria, and tabulates feasibility statistics
across an `(n, d)` grid and a family of relaxations of the KSS distribution
(Taylor decay, Bernoulli sparsity, sign restriction, Uniform marginals). It
also carries the three supplementary analyses: sign structure at fixed second
moment, orthant occupancy of the real roots, and local stability of the
feasible equilibria.

## Math summary

Each equilibrium equation is a polynomial of total degree `d`:

    P_i(x) = Σ_{|l| ≤ d}  a^(i)_l · x^l,        i = 1, …, n,

with multi-index `l = (l_1, …, l_n)`, monomial
`x^l = x_1^{l_1} ⋯ x_n^{l_n}`, and coefficients `a^(i)_l` independent across
`(i, l)`. The **KSS** distribution draws them zero-mean Gaussian with

    Var(a^(i)_l) = multinomial(d ; l_1, …, l_n, d − |l|)
                 = d! / (l_1! ⋯ l_n! · (d − |l|)!)

(supplement Eq. 14), under which the expected real-root and positive-orthant
root counts have closed forms

    E[N_R ]  =  √d ^ n          (Shub–Smale 1993)
    E[N_R+]  = (√d / 2) ^ n     (orthant symmetry of KSS)

These two identities served as the closed-form gate during development;
the gating script has since been archived under `scripts/old_scripts/`
(gitignored — see *Archived scripts* below) and the test suite (`Pkg.test()`)
is now the primary sanity check.

The remaining ensembles relax KSS along one axis each — variance, sparsity,
sign, distribution family — and are implemented as **composable wrappers**
around the variance schedule so any subset can be stacked in any order
(see *Ensembles* below). Probability of feasibility
`P_f(n, d) = P(N_R+ ≥ 1)` is estimated by Monte Carlo across the same `(n, d)`
grid for every relaxation.

## Repo layout

```
random_zoo_hoi/
├── Project.toml, Manifest.toml    (Julia env; Manifest gitignored)
├── README.md, LICENSE
├── src/
│   ├── RandomZooHOI.jl            top-level module; public API
│   ├── sampling.jl                variance schedules + composable wrappers
│   ├── solve.jl                   HC.solve wrapper + complex/real/positive filters
│   ├── count.jl                   counters + prob_feasibility (generic + fast path)
│   ├── orthants.jl                orthant-occupancy classifier + estimators
│   ├── stability.jl               community-matrix classifier, M = diag(x*)·J
│   ├── selfreg.jl                 self-regulation mean on x_i²; bbar = 0 is KSS
│   └── analytics.jl               closed-form E[N_R], E[N_R+]
├── scripts/                       Julia compute + central Python figure
│   ├── prob_feasibility_cell.jl   per-cell driver for the feasibility sweep
│   ├── merge_prob_feasibility.jl  aggregate per-chunk CSVs → tidy table
│   ├── sweep_prob_feasibility.sbatch     SLURM job array (full sweep)
│   ├── rerun_sparse_feasibility.sbatch   sparse re-run, cost-tapered chunks
│   ├── rerun_sparse_packed.sbatch        its cheap cells, 100 to a job
│   ├── topup_kss_n7_d6.sbatch            missing chunks of kss (7, 6)
│   ├── sign_bias_block.jl         every sign-bias cell at one (n, d)
│   ├── sweep_sign_bias_grid.sh    3×3 (b_growth, b_inter) grid
│   ├── moment_matched_block.jl    the four moment-matched cells at one (n, d)
│   ├── sweep_moment_matched.sh    moment-matched quartet
│   ├── sign_*_densities.jl        coefficient densities behind the insets
│   ├── orthant_stats_cell.jl      one orthant cell, full root enumeration
│   ├── sweep_orthant_stats.{sh,sbatch}   orthant sweep (workstation / SLURM)
│   ├── merge_orthant_stats.jl     pool orthant cells trial-wise
│   ├── selfreg_cell.jl            one stability cell
│   ├── merge_selfreg.jl           pool stability cells trial-wise
│   ├── pf_vs_pstab.jl             P_f vs P_stab table (bbar = 0)
│   ├── make_emergent_feasibility_figure.py   Fig. 1 (phase transition)
│   └── old_scripts/               archived / non-paper scripts (gitignored)
├── figures/scripts/               Python figure renderers (CSV → PDF)
│   ├── obs_vs_pred_and_truncated.py      Fig. 2 (obs-vs-pred + truncated)
│   ├── feasibility_relaxations_multipanel.py   SI (2×2 relaxations)
│   ├── sign_bias_grid_{feasibility,densities}.py    SI (sign-bias grid)
│   ├── sign_structure_{feasibility,densities}.py    SI (moment-matched quartet)
│   ├── pf_vs_pstab.py                    SI (feasibility vs stability)
│   └── orthant_{histogram,independence,pf_decomposition}.py   SI (orthants)
├── figures/pdfs/                  rendered PDFs (gitignored)
├── output/                        Julia-written CSVs (~17 MB total, committed)
│   ├── prob_feasibility.csv             merged sweep table
│   ├── prob_feasibility/                per-chunk CSVs from the sweeps (3665 files)
│   ├── sign_{bias_grid,structure}_densities.csv   density tables (insets)
│   ├── orthant_{hist,stats}.csv         merged orthant tables
│   └── pf_vs_pstab.csv                  feasibility vs stability table
└── test/runtests.jl               unit + smoke tests
```

The `src/` layers are deliberately decoupled: new ensembles plug into
`sampling.jl` via a variance schedule, new classifiers land in new files
alongside `count.jl` (`orthants.jl`, `stability.jl`). `solve.jl` and
`count.jl` are stable.

## Quickstart

```bash
# 1. Julia env (one-time; downloads HomotopyContinuation + friends, ~1 min)
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

# 2. Test suite (fast)
julia --project=. -e 'using Pkg; Pkg.test()'

# 3. Python env for figure rendering
source .venv/bin/activate     # matplotlib / numpy / pandas only
```

Interactive use:

```julia
using Random, HomotopyContinuation, RandomZooHOI

F = sample_kss_system(4, 3; rng = MersenneTwister(0))
R = solve_system(F)
count_real(R), count_positive(R)

# Monte Carlo P(feasibility), fast path (parametric homotopy at fixed (n, d))
prob_feasibility(4, 3; trials = 500)                                       # KSS
prob_feasibility(4, 3; variance_schedule = taylor_variance, trials = 500)  # Taylor
```

## Ensembles

All ensembles are exposed through a single keyword `variance_schedule` on
`sample_kss_system` / `sample_kss_parametric` / `prob_feasibility`. The
base schedules are bare callables `(d, l) → σ²`; the relaxation wrappers
overlay the slots they own in the per-`(i, l)` spec quintuple
`(σ², p_keep, sgn, dist, μ)` and delegate the rest to a `base`, so they
compose recursively in any order. The one exception is `sgn`, which has a
single owner — stacking `truncated_variance` with `signed_variance`
throws rather than silently resolving last-writer-wins.

| Ensemble        | Constructor                                              | Effect                                                                                       |
| --------------- | -------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| KSS             | `multinomial_variance`                                   | Default. `Var(a_l) = multinomial(d; l, d−|l|)`.                                              |
| Taylor          | `taylor_variance` (`rate = 1` default)                   | `Var(a_l) = rate^{2|l|} / (∏ l_j!)^2`. Models a truncated Taylor expansion.                  |
| Taylor (decay)  | `(d, l) -> taylor_variance(d, l; rate = 0.5)`            | Steeper variance decay in `|l|` (`taylor05` ensemble in the sweep).                          |
| Sparse          | `sparse_variance(; p, base, min_masked_order = 2)`       | Per-`(i, l)` Bernoulli retention `p`, applied only to multi-indices with `|l| ≥ min_masked_order` — the default 2 masks every higher-order interaction (three-way and above), leaving growth rates and pairwise couplings dense. Mask redrawn each MC trial. |
| Truncated       | `truncated_variance(; base = taylor_variance)`           | Sign-restricted draws: `+|·|` on the constant term, `−|·|` everywhere else. Maps the polynomial to the standard GLV competitive form. |
| Uniform         | `uniform_variance(; base = taylor_variance)`             | Swaps each marginal from `N(0, σ²)` to `U(−√(3σ²), +√(3σ²))`, keeping `Var` identical so the second-moment structure is preserved. |
| Signed          | `signed_variance(; b_growth, b_inter, μ_growth, μ_inter, s_growth, s_inter, base)` | Sign bias `b ∈ [−1, 1]` (fold onto `sign(b)·|·|` with probability `|b|`), a σ-relative mean shift and a σ scale, set independently on `\|l\| = 0` and `\|l\| ≥ 1`. The fold preserves `E[a²] = σ²`; `fold_moments(b)` gives the shift and scale that keep it there after recentring. Competition is **negative** `b_inter`; `truncated_variance()` ≡ `signed_variance(; b_growth = 1.0, b_inter = -1.0)`. |

Stacking is order-independent — all three of

```julia
truncated_variance(; base = sparse_variance(; p = 0.3, base = taylor_variance))
sparse_variance(; p = 0.3, base = truncated_variance(; base = taylor_variance))
uniform_variance(; base = truncated_variance(; base = sparse_variance(; p = 0.3,
                                                          base = taylor_variance)))
```

build the same logical ensemble. The test suite (`test/runtests.jl`) checks
this explicitly for `truncated ∘ sparse` and `uniform ∘ sparse ∘ truncated`.

## Reproducing the figures

The paper uses nine figures from this repo:

| Figure                                              | Renderer                                                  | Reads                                              |
| --------------------------------------------------- | --------------------------------------------------------- | -------------------------------------------------- |
| `emergent_feasibility.pdf` (main Fig. 1)            | `scripts/make_emergent_feasibility_figure.py`             | `output/prob_feasibility/kss_*.csv` (per-chunk)    |
| `obs_vs_pred_and_truncated.pdf` (main Fig. 2)       | `figures/scripts/obs_vs_pred_and_truncated.py`            | `output/prob_feasibility.csv` (merged) + `output/prob_feasibility/truncated_*.csv` (per-chunk) |
| `feasibility_relaxations_multipanel.pdf` (SI)       | `figures/scripts/feasibility_relaxations_multipanel.py`   | `output/prob_feasibility/{ensemble}_*.csv` (per-chunk) |
| `sign_bias_grid_feasibility.pdf` (SI)               | `figures/scripts/sign_bias_grid_feasibility.py`           | `output/prob_feasibility/signed_*.csv` (per-cell) + `output/sign_bias_grid_densities.csv` |
| `sign_structure_feasibility.pdf` (SI)               | `figures/scripts/sign_structure_feasibility.py`           | `output/prob_feasibility/signed_*.csv` (per-cell) + `output/sign_structure_densities.csv` |
| `pf_vs_pstab.pdf` (SI)                              | `figures/scripts/pf_vs_pstab.py`                          | `output/pf_vs_pstab.csv`                           |
| `orthant_histogram.pdf` (SI)                        | `figures/scripts/orthant_histogram.py`                    | `output/orthant_hist.csv`                          |
| `orthant_independence.pdf` (SI)                     | `figures/scripts/orthant_independence.py`                 | `output/orthant_stats.csv`                         |
| `orthant_pf_decomposition.pdf` (SI)                 | `figures/scripts/orthant_pf_decomposition.py`             | `output/orthant_stats.csv`                         |

Every CSV needed to render the paper's figures is checked into the repo
(~17 MB total), so all nine render with no Julia compute:

```bash
source .venv/bin/activate
python scripts/make_emergent_feasibility_figure.py
for f in figures/scripts/*.py; do python "$f"; done
```

The per-trial tables behind `orthant_{hist,stats}.csv` and `pf_vs_pstab.csv`
are not committed; rebuilding those three means re-running the cells (see
*Supplementary analyses* below). To re-run the feasibility Monte Carlo from
scratch, see *Feasibility sweep*.

## Feasibility sweep

The full Monte Carlo sweep is a `(ensemble, n, d, p)` grid

    ensembles = (kss, taylor, truncated, sparse, uniform, taylor05)
    n         = 1, …, 7
    d         = 1, …, 6
    p         = 0.10, 0.30, 0.50, 0.80      # only consumed by `sparse`
    K_total   = 1000 trials per cell (= CHUNKS_PER_CELL × K_chunk)

split into 10 chunks per cell so the SLURM job array can scale. Dense
ensembles (everything other than `sparse`) ignore `p` and only run at
`p_idx = 0`, so effective compute is 3780 cells. The committed `sparse`
cells cover `n = 1, …, 6`.

A single cell:

```bash
# CLI: prob_feasibility_cell.jl <ensemble> <n> <d> <K> <seed> <p> [out_csv]
# p is positional but ignored by kss/taylor/truncated/uniform/taylor05.
julia --project=. -t auto scripts/prob_feasibility_cell.jl kss       3 4 500 20260519 0.30
julia --project=. -t auto scripts/prob_feasibility_cell.jl truncated 3 4 500 20260519 0.30
julia --project=. -t auto scripts/prob_feasibility_cell.jl sparse    3 4 500 20260519 0.30
```

writes a one-row CSV under `output/prob_feasibility/`. The merge step

```bash
julia --project=. scripts/merge_prob_feasibility.jl
```

aggregates every per-chunk CSV into a single tidy table at
`output/prob_feasibility.csv` (one row per `(ensemble, n, d, p)` with summed
`K`, summed `n_feasible`, recomputed Wald SE, and `n_chunks`).

## Supplementary analyses

Cells are restartable: one whose output exists is skipped.

**Sign structure.** Two grids at `n, d ≤ 5` and fixed second moment
`E[a²] = σ²`, both under
common random numbers — the seed depends on `(n, d)` only, so sibling cells
fold the same Gaussian draws and are read as paired differences.

```bash
scripts/sweep_sign_bias_grid.sh       # 3×3 (b_growth, b_inter) grid, K = 300
scripts/sweep_moment_matched.sh       # skew × mean quartet, K = 300
julia --project=. scripts/sign_bias_grid_densities.jl
julia --project=. scripts/sign_structure_densities.jl
```

**Orthant occupancy.** Full root enumeration (no early stop), recording the
sign orthant of every real root per trial, for KSS and its competitive
sign-restricted counterpart at `n, d ≤ 5`.

```bash
CALIBRATE=1 scripts/sweep_orthant_stats.sh    # time the worst cell first
scripts/sweep_orthant_stats.sh                # K = 1000
julia --project=. scripts/merge_orthant_stats.jl
```

**Stability.** Spectral abscissa of the community matrix `M = diag(x*)·J` at
every feasible equilibrium. `P_f` and `P_stab` are measured on the same
trials.

```bash
# CLI: selfreg_cell.jl <n> <d> <K> <seed>
julia --project=. -t auto scripts/selfreg_cell.jl 4 5 500 20264609
julia --project=. scripts/merge_selfreg.jl
julia --project=. scripts/pf_vs_pstab.jl
```

### SLURM (Midway3)

The `.sbatch` files set `--account=pi-salesina --partition=caslake`
for UChicago RCC. Edit those if running elsewhere.

```bash
# Full feasibility sweep: 10080 array tasks, ~3780 effective
sbatch scripts/sweep_prob_feasibility.sbatch                          # K=1000
K=2000 CHUNKS_PER_CELL=20 sbatch scripts/sweep_prob_feasibility.sbatch # finer
julia --project=. scripts/merge_prob_feasibility.jl                   # after
```

## Public API

Re-exported from `RandomZooHOI`:

    # Sampling
    sample_kss_system, sample_kss_parametric
    multinomial_variance, taylor_variance
    sparse_variance,    SparseSchedule
    truncated_variance, TruncatedSchedule
    uniform_variance,   UniformSchedule
    signed_variance,    SignedSchedule, fold_moments
    sample_selfreg_parametric, self_quadratic_slots, selfreg_means

    # Solving / classifying
    solve_system, all_complex_roots, real_roots, positive_roots
    count_complex, count_real, count_positive
    prob_feasibility

    # Stability
    f_jacobian, community_matrix, max_real_eig, is_stable, feasible_stability

    # Orthant occupancy
    orthant_index, n_orthants, feasible_orthant, orthant_occupancy
    orthant_stats, orthant_histogram, orthant_summary

    # Closed-form predictions
    expected_real_roots, expected_positive_roots
