# scripts/orthant_stats_cell.jl
#
# Single-cell driver for the orthant-occupancy study (R3.2). Enumerates EVERY
# real root of K draws from one (ensemble, n, d) cell, records which of the 2^n
# sign orthants each lands in, and writes the raw per-trial tables plus the
# Julia-computed summaries.
#
# WHY FULL ENUMERATION. `prob_feasibility` passes a `stop_early_cb` that aborts
# tracking at the first positive endpoint — correct there, because the consumer
# only needs a `≥ 1` indicator, and the reason no CSV in
# `output/prob_feasibility/` can answer this question: every one of them has a
# truncated root enumeration by construction. `orthant_occupancy` drops the
# callback and pays for it (~3–5× per trial in the d > 4 corner).
#
# WHAT IT MEASURES. Two assumptions behind P_f ≈ 1 − (1 − 2^-n)^E[N_R]:
#   A (uniformity)    E[N_o] = E[N_R]/2^n. Exact given sign symmetry.
#   B (independence)  (N_o) | N_R = j is Multinomial(j, uniform). The
#                     approximation, exact only at d = 1.
# A is visible in a pooled histogram; B is not — so the per-trial occupancy is
# the unit of record, and the derived tables are computed here in Julia rather
# than left to the figure scripts.
#
# CLI:
#   julia --project=. -t auto scripts/orthant_stats_cell.jl \
#       <ensemble> <n> <d> <K> <seed> <chunk> [output_path]
#
# Args:
#   ensemble    "kss" | "competitive". The two arms differ ONLY in sign
#               structure; second moments are identical.
#   n, d, K     positive integers
#   seed        under the CRN policy a function of (n, d, chunk) ONLY, never of
#               the ensemble — both arms are unbiased or saturated in sign bias,
#               so neither takes `_draw_params`' partial-fold branch and trial k
#               of the two arms folds the SAME Gaussian draw. Choosing the seed
#               is the caller's job; see `sweep_orthant_stats.sh`.
#   chunk       chunk index, tagged into the filename as `_chunk<c>`. Chunks of
#               one cell carry different seeds and are pooled by
#               `merge_orthant_stats.jl`, which re-runs the estimators over the
#               concatenated trials rather than averaging summaries.
#   output_path optional; defaults to
#                 output/orthant_stats/<ensemble>_n<n>_d<d>_chunk<c>.csv
#               and fixes the sibling paths of the other four tables.
#
# Four files per cell, written raw-first:
#   output/orthant_occupancy/<stem>.csv  trial × orthant × count (occupied only)
#   output/orthant_trials/<stem>.csv     per-trial diagnostics
#   output/orthant_hist/<stem>.csv       pooled f_o per orthant        (P1)
#   output/orthant_stats/<stem>.csv      one row: the cell summary  (P2 + T1)
# The stats row is written LAST, so the resume logic — which keys on it — can
# treat its existence as implying the other three.
#
# Example (one cell):
#   julia --project=. -t auto scripts/orthant_stats_cell.jl kss 3 3 300 20260902 0
#
# Threads: `julia -t N` / JULIA_NUM_THREADS. `orthant_occupancy` parallelises
# the K trials and prints a flushed progress line per batch, because SLURM
# block-buffers redirected output.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Random, Printf, Logging
using DataFrames, CSV
using RandomZooHOI

const ENSEMBLES = ("kss", "competitive")

# The two arms. `signed_variance` and `truncated_variance` both DEFAULT to
# `base = taylor_variance`; that default must be overridden here. The formula
# under test is the KSS one, so the baseline is `multinomial_variance` — not
# the Taylor base Experiments A and B inherit. The competitive arm is the only
# direct measurement of assumption A failing.
function build_schedule(name::AbstractString)
    if name == "kss"
        return multinomial_variance
    elseif name == "competitive"
        return signed_variance(; b_growth = 1.0, b_inter = -1.0,
                                 base = multinomial_variance)
    else
        error("unknown ensemble $(name); choose one of $(ENSEMBLES)")
    end
end

const TABLES = ("orthant_occupancy", "orthant_trials", "orthant_hist",
                "orthant_stats")

_stem(ensemble, n, d, chunk) = @sprintf("%s_n%d_d%d_chunk%d", ensemble, n, d, chunk)

_default_out(ensemble, n, d, chunk) =
    joinpath(@__DIR__, "..", "output", "orthant_stats",
             _stem(ensemble, n, d, chunk) * ".csv")

# Sibling paths for the other four tables: same basename, sibling directory
# (output/orthant_stats/x.csv → output/orthant_<table>/x.csv). `abspath` so a
# bare filename cannot produce an empty path component.
function _sibling(output_path, table::AbstractString)
    table in TABLES || error("unknown table $(table)")
    dir = dirname(abspath(output_path))
    return joinpath(dirname(dir), table, basename(output_path))
end

function _parse_args(args)
    6 ≤ length(args) ≤ 7 || error(
        "Usage: orthant_stats_cell.jl <ensemble> <n> <d> <K> <seed> <chunk> [output_path]")
    ensemble = String(args[1])
    ensemble in ENSEMBLES ||
        error("unknown ensemble $(ensemble); choose one of $(ENSEMBLES)")
    n     = parse(Int, args[2]);  n ≥ 1     || error("n must be ≥ 1")
    d     = parse(Int, args[3]);  d ≥ 1     || error("d must be ≥ 1")
    K     = parse(Int, args[4]);  K ≥ 1     || error("K must be ≥ 1")
    seed  = parse(Int, args[5])
    chunk = parse(Int, args[6]);  chunk ≥ 0 || error("chunk must be ≥ 0")
    output_path = length(args) == 7 ? String(args[7]) :
                                      _default_out(ensemble, n, d, chunk)
    return (; ensemble, n, d, K, seed, chunk, output_path)
end

# Atomic write, mirroring `prob_feasibility_cell.jl`: a SLURM kill mid-write
# must not leave a partial CSV for the merge step to concatenate.
function _write_atomic(path::AbstractString, df::DataFrame)
    mkpath(dirname(path))
    tmp = path * ".tmp"
    CSV.write(tmp, df)
    mv(tmp, path; force = true)
    return path
end

# Long format, so cells merge across n without ragged 2^n columns. Occupied
# orthants only — an absent (trial, orthant) pair is a zero count, and at
# n = 5 the zeros would be the majority of the rows.
function _occupancy_df(cfg, res)
    trial   = Int[]
    orthant = Int[]
    count_  = Int[]
    for k in 1:cfg.K, (o, c) in sort!(collect(res.occupancy[k]))
        push!(trial, k); push!(orthant, o); push!(count_, c)
    end
    m = length(trial)
    return DataFrame(ensemble = fill(cfg.ensemble, m),
                     n        = fill(cfg.n, m),
                     d        = fill(cfg.d, m),
                     seed     = fill(cfg.seed, m),
                     trial    = trial,
                     orthant  = orthant,
                     count    = count_)
end

function _trials_df(cfg, res)
    return DataFrame(ensemble      = fill(cfg.ensemble, cfg.K),
                     n             = fill(cfg.n, cfg.K),
                     d             = fill(cfg.d, cfg.K),
                     seed          = fill(cfg.seed, cfg.K),
                     trial         = 1:cfg.K,
                     n_paths       = res.n_paths,
                     n_success     = res.n_success,
                     n_singular    = res.n_singular,
                     n_infinity    = res.n_infinity,
                     n_real        = res.n_real,
                     n_positive    = res.n_positive,
                     min_abs_coord = res.min_abs_coord)
end

# Label columns prepended to a derived table. `chunk` is on the row because the
# merge groups on (ensemble, n, d) and pools chunks; without it a per-chunk row
# could not be traced back to the run that produced it.
_label(cfg, m) = (ensemble = fill(cfg.ensemble, m), n = fill(cfg.n, m),
                  d = fill(cfg.d, m), seed = fill(cfg.seed, m),
                  chunk = fill(cfg.chunk, m))

"""
    run_cell(cfg) -> NamedTuple

Compute one cell and write its five CSVs. `cfg` is the NamedTuple `_parse_args`
returns.

Split out of `main` for the same reason `prob_feasibility_cell.jl`'s is: so a
sibling driver could run several cells in one process without the schedule
construction, naming, schemas, atomic write or the per-cell
`MersenneTwister(seed)` acquiring a second definition.
"""
function run_cell(cfg)
    schedule = build_schedule(cfg.ensemble)

    @info "orthant_stats_cell" ensemble=cfg.ensemble n=cfg.n d=cfg.d K=cfg.K seed=cfg.seed chunk=cfg.chunk threads=Threads.nthreads()

    rng = MersenneTwister(cfg.seed)
    t0  = time()
    res = orthant_occupancy(cfg.n, cfg.d;
                            variance_schedule = schedule,
                            trials            = cfg.K,
                            rng               = rng,
                            progress          = true,
                            label             = _stem(cfg.ensemble, cfg.n, cfg.d, cfg.chunk))
    dt  = time() - t0

    st   = orthant_summary(res)
    hist = orthant_histogram(cfg.n, res.occupancy)

    @info @sprintf("(%s, n=%d, d=%d) S_ratio=%.4f±%.4f  D_ratio=%.4f±%.4f  Pf_emp=%.4f  err_indep=%+.4f  err_jensen=%+.4f  (%.1fs, %d threads)",
                   cfg.ensemble, cfg.n, cfg.d, st.S_ratio, st.S_ratio_se,
                   st.D_ratio, st.D_ratio_se, st.Pf_emp, st.err_indep,
                   st.err_jensen, dt, Threads.nthreads())
    st.fail_rate > 0 &&
        @warn "paths lost — headline ratios also reported over the clean subset" fail_rate=st.fail_rate K_clean=st.K_clean
    st.boundary_frac > 0 &&
        @warn "real roots near an orthant boundary" boundary_frac=st.boundary_frac

    # `K` comes from `st`, never duplicated here: two kwargs of the same name
    # (one explicit, one from the splat) resolve silently rather than erroring.
    st.K == cfg.K || error("summary K = $(st.K) ≠ requested K = $(cfg.K)")
    stats_df = DataFrame(; _label(cfg, 1)...,
                         threads = [Threads.nthreads()], seconds = [dt],
                         (k => [v] for (k, v) in pairs(st))...)
    hist_df  = hcat(DataFrame(; _label(cfg, length(hist))...), DataFrame(hist))

    # Raw tables first, stats last: the resume logic keys on the stats file, so
    # its existence must imply the other three are complete.
    for (table, df) in (("orthant_occupancy", _occupancy_df(cfg, res)),
                        ("orthant_trials",    _trials_df(cfg, res)),
                        ("orthant_hist",      hist_df))
        path = _sibling(cfg.output_path, table)
        _write_atomic(path, df)
        @info "wrote $(path)"
    end
    _write_atomic(cfg.output_path, stats_df)
    @info "wrote $(cfg.output_path)"

    return (; stats = st, seconds = dt, output_path = cfg.output_path)
end

function main()
    run_cell(_parse_args(ARGS))
    return nothing
end

# Program entry only, so a sibling driver can `include` this file for
# `run_cell` without immediately running a cell parsed from its own ARGS.
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
