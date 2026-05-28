# RandomZooHOI

Numerical workbench for random Generalized Lotka–Volterra (GLV) systems with
higher-order interactions (HOIs). For `n` species at interaction order `d`,
the equilibrium equations are polynomial systems of total degree `d` in `n`
variables; under a specific Gaussian variance schedule on the coefficients
they coincide exactly with the Kostlan–Shub–Smale (KSS) ensemble of random
polynomial systems. This repository samples GLV+HOI coefficient tensors,
hands them to a homotopy-continuation solver
([HomotopyContinuation.jl](https://www.juliahomotopycontinuation.org/)),
classifies the resulting equilibria, and tabulates feasibility statistics
across an `(n, d)` grid and a family of relaxations of the KSS distribution
(Taylor decay, Bernoulli sparsity, sign restriction, Uniform marginals).

Companion manuscript and supplement live in `manuscript/` (`main.pdf`,
`supplement.pdf`).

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
│   └── analytics.jl               closed-form E[N_R], E[N_R+]
├── scripts/                       Julia compute + central Python figure
│   ├── prob_feasibility_cell.jl   per-cell driver for the feasibility sweep
│   ├── merge_prob_feasibility.jl  aggregate per-chunk CSVs → tidy table
│   ├── sweep_prob_feasibility.sbatch     SLURM job array (full sweep)
│   ├── make_emergent_feasibility_figure.py   Fig. 1 (phase transition)
│   └── old_scripts/               archived / non-paper scripts (gitignored)
├── figures/scripts/               Python figure renderers (CSV → PDF)
│   ├── obs_vs_pred_and_truncated.py      Fig. 2 (obs-vs-pred + truncated)
│   └── feasibility_relaxations_multipanel.py   SI Fig. (2×2 relaxations)
├── figures/pdfs/                  rendered PDFs (gitignored)
├── output/                        Julia-written CSVs
│   ├── prob_feasibility.csv             committed; merged sweep table (~24 KB)
│   └── prob_feasibility/                per-chunk CSVs from the sweep (gitignored)
├── manuscript/                    main.tex + supplement.tex (+ PDFs)
├── notes/                         working notes; cited equation numbers
└── test/runtests.jl               unit + smoke tests
```

The four `src/` modules are deliberately decoupled: new ensembles plug into
`sampling.jl` via a variance schedule, new classifiers (stability filters,
Pf-style estimators, …) land in new files alongside `count.jl`. `solve.jl`
and `count.jl` are stable.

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
overlay one slot of the per-`(i, l)` spec quadruple
`(σ², p_keep, sgn, dist)` and delegate the rest to a `base`, so they
compose recursively in any order.

| Ensemble        | Constructor                                              | Effect                                                                                       |
| --------------- | -------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| KSS             | `multinomial_variance`                                   | Default. `Var(a_l) = multinomial(d; l, d−|l|)`.                                              |
| Taylor          | `taylor_variance` (`rate = 1` default)                   | `Var(a_l) = rate^{2|l|} / (∏ l_j!)^2`. Models a truncated Taylor expansion.                  |
| Taylor (decay)  | `(d, l) -> taylor_variance(d, l; rate = 0.5)`            | Steeper variance decay in `|l|` (`taylor05` ensemble in the sweep).                          |
| Sparse          | `sparse_variance(; p, base, min_masked_order = 3)`       | Per-`(i, l)` Bernoulli retention `p`, applied only to multi-indices with `|l| ≥ min_masked_order`. Mask redrawn each MC trial. |
| Truncated       | `truncated_variance(; base = taylor_variance)`           | Sign-restricted draws: `+|·|` on the constant term, `−|·|` everywhere else. Maps the polynomial to the standard GLV competitive form. |
| Uniform         | `uniform_variance(; base = taylor_variance)`             | Swaps each marginal from `N(0, σ²)` to `U(−√(3σ²), +√(3σ²))`, keeping `Var` identical so the second-moment structure is preserved. |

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

The paper uses three figures from this repo:

| Figure                                              | Renderer                                                  | Reads                                              |
| --------------------------------------------------- | --------------------------------------------------------- | -------------------------------------------------- |
| `emergent_feasibility.pdf` (main Fig. 1)            | `scripts/make_emergent_feasibility_figure.py`             | `output/prob_feasibility/kss_*.csv` (per-chunk)    |
| `obs_vs_pred_and_truncated.pdf` (main Fig. 2)       | `figures/scripts/obs_vs_pred_and_truncated.py`            | `output/prob_feasibility.csv` (merged) + `output/prob_feasibility/truncated_*.csv` (per-chunk) |
| `feasibility_relaxations_multipanel.pdf` (SI)       | `figures/scripts/feasibility_relaxations_multipanel.py`   | `output/prob_feasibility/{ensemble}_*.csv` (per-chunk) |

The Julia → Python boundary is hard: Julia writes CSVs to `output/`, Python
reads them and writes PDFs to `figures/pdfs/`. No plotting deps in
`Project.toml`; Python never touches the solver.

The merged sweep table `output/prob_feasibility.csv` (~24 KB) is checked
into the repo so Fig. 2 panel A can be regenerated with no Julia
compute. The per-chunk CSVs under `output/prob_feasibility/` are
**gitignored** and must be regenerated before Fig. 1, Fig. 2 panel B, or
the SI multipanel can be rendered — run the sweep (next section) and
then:

```bash
source .venv/bin/activate
python scripts/make_emergent_feasibility_figure.py
python figures/scripts/obs_vs_pred_and_truncated.py
python figures/scripts/feasibility_relaxations_multipanel.py
```

## Feasibility sweep

The full Monte Carlo sweep is a `(ensemble, n, d, p)` grid

    ensembles = (kss, taylor, truncated, sparse, uniform, taylor05)
    n         = 1, …, 7
    d         = 1, …, 6
    p         = 0.10, 0.30, 0.50, 0.80      # only consumed by `sparse`
    K_total   = 1000 trials per cell (= CHUNKS_PER_CELL × K_chunk)

split into 10 chunks per cell so the SLURM job array can scale. Dense
ensembles (everything other than `sparse`) ignore `p` and only run at
`p_idx = 0`, so effective compute is 3780 cells.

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

### SLURM (Midway3)

`sweep_prob_feasibility.sbatch` sets `--account=pi-salesina --partition=caslake`
for UChicago RCC. Edit those if running elsewhere.

```bash
# Full feasibility sweep: 10080 array tasks, ~3780 effective
sbatch scripts/sweep_prob_feasibility.sbatch                          # K=1000
K=2000 CHUNKS_PER_CELL=20 sbatch scripts/sweep_prob_feasibility.sbatch # finer
julia --project=. scripts/merge_prob_feasibility.jl                   # after
```

Re-running is safe — tasks whose per-chunk CSV already exists are skipped.
Commit `Manifest.toml` (gitignored locally) before SLURM if exact
reproducibility on the cluster matters.

## Archived scripts

`scripts/old_scripts/` (gitignored) holds scripts that were used during
development but are not needed to reproduce the paper's figures:
closed-form validation (`validate_root_counts.jl{,.sbatch}`), the
variance-structure heatmap (`variance_structure.jl`, `variance_structure.py`),
the legacy KSS-vs-Taylor sweep, the fast-path microbenchmark, the
per-ensemble feasibility panels (subsumed by the multipanel SI figure),
and a B&W variant of the obs-vs-pred scatter. They remain on disk locally
but are excluded from the published repo.

## Public API

Re-exported from `RandomZooHOI`:

    # Sampling
    sample_kss_system, sample_kss_parametric
    multinomial_variance, taylor_variance
    sparse_variance,    SparseSchedule
    truncated_variance, TruncatedSchedule
    uniform_variance,   UniformSchedule

    # Solving / classifying
    solve_system, all_complex_roots, real_roots, positive_roots
    count_complex, count_real, count_positive
    prob_feasibility

    # Closed-form predictions
    expected_real_roots, expected_positive_roots

## Citation

```
@misc{lechon-alonso_random_glv_hoi,
  author = {Lech\'on-Alonso, Pablo},
  title  = {Random Generalized Lotka-Volterra Systems with Higher-Order
            Interactions},
  year   = {2026},
  note   = {Manuscript in preparation. Repository: random_zoo_hoi.}
}
```
