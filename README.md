# RandomZooHOI

Numerical infrastructure for studying feasibility in random Generalized
Lotka-Volterra (GLV) systems with higher-order interactions (HOIs). The
governing equilibrium equations for `n` species at interaction order `d`
are polynomial systems of total degree `d` in `n` variables, and — under a
specific Gaussian variance schedule on the coefficients — they coincide
exactly with the Kostlan-Shub-Smale (KSS) ensemble of random polynomials.
This repository is the workbench for that equivalence: it samples GLV+HOI
coefficient tensors, hands them to a homotopy-continuation solver, and
classifies the resulting equilibria. The motivation is the `d = 4`
feasibility transition observed empirically in random ecosystems with
quartic interactions — but this repo is research-in-progress and is not the
paper.

## Math summary

Each GLV+HOI equilibrium equation is a polynomial of total degree `d`:

    P_i(x) = Σ_{|l| ≤ d}  a^(i)_l · x^l ,        i = 1, …, n,

with multi-index `l = (l_1, …, l_n)`, monomial `x^l = x_1^{l_1} ⋯ x_n^{l_n}`,
and coefficients `a^(i)_l` independent across `(i, l)`. Sampling them as
zero-mean Gaussians with

    Var(a^(i)_l) = multinomial(d ; l_1, …, l_n, d − |l|)
                 = d! / (l_1! ⋯ l_n! · (d − |l|)!)

(the user's SI Eq. 14) gives the KSS distribution. Under that distribution,
the expected number of real and positive solutions has a closed form:

    E[N_R ]  =  √d ^ n          (Shub-Smale 1993)
    E[N_R+]  = (√d / 2) ^ n     (orthant-symmetry of the KSS distribution)

These two identities are the only validation target for this initial repo.

## Repo layout

```
random_zoo_hoi/
├── Project.toml
├── Manifest.toml          (gitignored)
├── README.md
├── LICENSE
├── .gitignore
├── src/
│   ├── RandomZooHOI.jl    top-level module; re-exports the public API
│   ├── sampling.jl        sample_kss_system, multinomial_variance
│   ├── solve.jl           solve_system + complex/real/positive filters
│   ├── count.jl           count_complex / count_real / count_positive
│   └── analytics.jl       expected_real_roots, expected_positive_roots
├── scripts/
│   └── validate_root_counts.jl   E[N_R] / E[N_R+] sweep (SI Fig 2 check)
├── test/
│   └── runtests.jl        fast sanity + smoke tests
├── notes/
│   ├── random_zoo_hoi.pdf
│   └── random_zoo_hoi_supplement.pdf
└── output/                CSVs from the validation sweep (gitignored)
```

## Quickstart

From the repo root:

```bash
# 1. Instantiate the environment (downloads HC + friends; first time ~1 min)
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

# 2. Run the fast test suite (well under a minute)
julia --project=. -e 'using Pkg; Pkg.test()'

# 3. Run the validation sweep (a few minutes for the default K = 200)
julia --project=. scripts/validate_root_counts.jl
```

The validation script writes `output/validate_root_counts.csv` with per-cell
sample means, predictions, relative errors, standard errors, and pass flags;
it also prints a one-line PASS/FAIL summary. Adjust `K`, `N_RANGE`, `D_RANGE`,
or the seed at the top of the script.

Use the package interactively as:

```julia
using Random, HomotopyContinuation, RandomZooHOI

F = sample_kss_system(4, 3; rng = MersenneTwister(0))
R = solve_system(F)
count_real(R), count_positive(R)
```

## Roadmap / planned extensions

The four core modules are deliberately decoupled. The only file that needs to
change to add new ensembles is `src/sampling.jl` (or a sibling that exposes
the same `(n, d; rng, variance_schedule) -> System` contract). Planned
extensions:

- **Variance-decay schedule** — Gaussian coefficients with variance shrinking
  in `|l|` (Taylor-expansion motivated). Implement by passing a custom
  `variance_schedule(d, l) -> Float64` to `sample_kss_system`; nothing
  downstream changes.
- **Sparse coefficient tensor** — drop a (random or structured) subset of the
  `a^(i)_l`. Same plug point: `variance_schedule` returns `0.0` for masked
  multi-indices.
- **Saturating-functional-response polynomialization** — convert
  Holling-style ODE systems into polynomial form, then sample / solve with
  the same downstream stack.

Stability filters, sign-pattern classifiers, and Pf-style real-root
estimators will land in new files (e.g. `src/stability.jl`,
`src/pfaffian.jl`) without touching `solve.jl` or `count.jl`.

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
