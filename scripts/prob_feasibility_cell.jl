# scripts/prob_feasibility_cell.jl
#
# Single-cell driver for the feasibility sweep. Estimates
#     P(N_R+ ≥ 1)
# for one (ensemble, n, d) cell of the (Taylor, KSS) × (n=1..7) × (d=1..6)
# grid via the parameter-homotopy fast path (`prob_feasibility(n, d)` in
# `count.jl`). Writes a single-row CSV.
#
# This is the unit of work for `sweep_prob_feasibility.sbatch`. The SLURM
# array maps SLURM_ARRAY_TASK_ID → (ensemble, n, d) and invokes this script
# once per cell.
#
# CLI:
#   julia --project=. scripts/prob_feasibility_cell.jl \
#       <ensemble> <n> <d> <K> <seed> <p> [key=value ...] [output_path]
#
# Args:
#   ensemble      "kss" | "taylor" | "truncated" | "sparse" | "uniform" |
#                 "taylor05" | "signed" (selects the variance schedule).
#   n, d, K, seed positive integers
#   p             connectance in [0,1]; only consumed by "sparse" (ignored
#                 for the dense ensembles but still required positionally
#                 so the CLI shape is uniform across ensembles).
#   key=value     optional, "signed" only — bg / bi (sign bias on the growth
#                 term and on the interactions, in [-1, 1]) and mg / mi (mean
#                 shift, in units of σ). Trailing and self-describing, so new
#                 ensemble knobs never churn the positional shape. Unknown
#                 keys error rather than defaulting silently: a typo'd knob
#                 that quietly ran the wrong ensemble under the right label
#                 is not detectable downstream.
#   output_path   any trailing arg without an "=" ; defaults to
#                   output/prob_feasibility/<ensemble>_n<n>_d<d>_p<p>[_bg..._bi...].csv
#                 The bias tag is load-bearing, not cosmetic — the sbatch /
#                 driver resume logic skips a cell whose file exists, so an
#                 untagged name would let the first (bg, bi) cell written
#                 stand in for all nine.
#
# Two files per cell:
#   output/prob_feasibility/<stem>.csv         one row — the aggregate
#   output/prob_feasibility_trials/<stem>.csv  one row per trial — the
#                                              per-trial 0/1 outcome
# The second exists because `n_feasible` is a sufficient statistic for one
# cell but not for a DIFFERENCE between two cells sharing a seed: under
# common random numbers the trials are paired, and the covariance term that
# shrinks the paired SE is recoverable only from the joint outcomes. Summing
# first discards it irreversibly. Join siblings on (n, d, seed, trial).
#
# For a whole (n, d) block of sign-bias cells use `sign_bias_block.jl`
# instead: it `include`s this file and calls `run_cell` once per cell in ONE
# process, which is bit-for-bit identical and pays HomotopyContinuation's
# per-system codegen once rather than once per cell. Run this script directly
# for a single cell, or from the SLURM array where one task IS one cell.
#
# Example (one cell of the R2.4 sign-bias grid):
#   julia --project=. -t auto scripts/prob_feasibility_cell.jl \
#       signed 4 4 300 20260825 0.00 bg=1.0 bi=0.0
#
# Threads: set with `julia -t N` or JULIA_NUM_THREADS. The fast-path
# `prob_feasibility(n, d)` parallelises the K Monte Carlo trials across
# those threads.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Random, Printf, Logging
using DataFrames, CSV
using RandomZooHOI

const ENSEMBLES = ("kss", "taylor", "truncated", "sparse", "uniform",
                   "taylor05", "signed")

# Whitelisted `key=value` knobs, with their defaults. Only "signed" reads
# them; passing one to any other ensemble is an error.
const KV_DEFAULTS = (bg = 0.0, bi = 0.0, mg = 0.0, mi = 0.0, sg = 1.0, si = 1.0)

# Admissible ranges for the merged knobs. Shared with `sign_bias_block.jl`,
# which builds its per-cell knobs directly instead of through `_parse_tail`;
# a second copy of the range would be free to drift from this one.
function _validate_kv(kv)
    for b in (:bg, :bi)
        -1 ≤ kv[b] ≤ 1 || error("$b must be in [-1, 1], got $(kv[b])")
    end
    for m in (:mg, :mi)
        isfinite(kv[m]) || error("$m must be finite, got $(kv[m])")
    end
    for s in (:sg, :si)
        (isfinite(kv[s]) && kv[s] > 0) ||
            error("$s must be finite and > 0, got $(kv[s])")
    end
    return kv
end

# Build a `variance_schedule` for the chosen ensemble at the given p and
# key=value knobs. Dense ensembles ignore p; sparse uses it for the
# per-(i, l) Bernoulli mask.
function build_schedule(name::AbstractString, p::Real, kv = KV_DEFAULTS)
    if name == "kss"
        return multinomial_variance
    elseif name == "taylor"
        return taylor_variance
    elseif name == "truncated"
        return truncated_variance()                     # base = taylor_variance
    elseif name == "sparse"
        return sparse_variance(; p = p, base = taylor_variance)
    elseif name == "uniform"
        return uniform_variance()                       # base = multinomial_variance (KSS)
    elseif name == "taylor05"
        return (d, l) -> taylor_variance(d, l; rate = 0.5)
    elseif name == "signed"
        # base = taylor_variance, so (bg, bi) = (0, 0) reproduces the
        # `taylor` ensemble exactly — same schedule, same RNG stream — and
        # (1, -1) reproduces `truncated`. Both corners of the R2.4 grid are
        # therefore consistency checks against rows already on disk.
        return signed_variance(; b_growth = kv.bg, b_inter = kv.bi,
                                 μ_growth = kv.mg, μ_inter = kv.mi,
                                 s_growth = kv.sg, s_inter = kv.si,
                                 base     = taylor_variance)
    else
        error("unknown ensemble $(name); choose one of $(ENSEMBLES)")
    end
end

# Split the trailing args into `key=value` knobs and an optional output
# path (the one trailing arg carrying no "="), then overlay the knobs on
# KV_DEFAULTS. Every rejection here is deliberate: an unknown key, a
# non-numeric value, a repeated key, or a knob handed to an ensemble that
# cannot read it would each produce a run whose CSV label disagrees with
# the ensemble actually sampled — invisible once merged.
function _parse_tail(tail, ensemble::AbstractString)
    kv          = Dict{Symbol, Float64}()
    output_path = nothing
    for a in tail
        arg = String(a)
        if occursin('=', arg)
            k, v = split(arg, '='; limit = 2)
            key  = Symbol(k)
            haskey(KV_DEFAULTS, key) || error(
                "unknown key `$k`; known keys: $(join(keys(KV_DEFAULTS), ", "))")
            haskey(kv, key) && error("key `$k` given more than once")
            val = tryparse(Float64, v)
            val === nothing && error("key `$k` expects a number, got `$v`")
            kv[key] = val
        else
            output_path === nothing ||
                error("more than one positional output path: `$output_path` and `$arg`")
            output_path = arg
        end
    end
    if ensemble != "signed" && !isempty(kv)
        error("key=value args ($(join(sort(string.(keys(kv))), ", "))) are only " *
              "read by the `signed` ensemble, got `$ensemble`")
    end
    # Unset knobs take their (always admissible) default, so validating the
    # merged NamedTuple is the same check as validating only what was given.
    merged = (; (k => get(kv, k, v) for (k, v) in pairs(KV_DEFAULTS))...)
    return _validate_kv(merged), output_path
end

# Cell filename. The (bg, bi) tag is mandatory for `signed` so the nine
# grid cells at one (n, d) occupy nine distinct paths — the resume logic
# is filename-based, so sharing a name would silently skip eight of them.
# The mean and scale tags are appended only at non-default values, which
# keeps Experiment A's names short without ever letting two parameter sets
# collide — the default is the identity for each, so an omitted tag and a
# tag at its default denote the same ensemble.
#
# `chunk` reproduces the `_chunk<c>` suffix that `sweep_prob_feasibility.sbatch`
# builds in shell; `sign_bias_block.jl` names its cells through here rather
# than re-deriving the stem, because the resume logic is filename-based and
# two writers disagreeing by one character would silently re-run everything.
function _default_out(ensemble, n, d, p, kv; chunk = nothing)
    stem = @sprintf("%s_n%d_d%d_p%.2f", ensemble, n, d, p)
    if ensemble == "signed"
        stem *= @sprintf("_bg%.2f_bi%.2f", kv.bg, kv.bi)
        iszero(kv.mg) || (stem *= @sprintf("_mg%.2f", kv.mg))
        iszero(kv.mi) || (stem *= @sprintf("_mi%.2f", kv.mi))
        isone(kv.sg)  || (stem *= @sprintf("_sg%.3f", kv.sg))
        isone(kv.si)  || (stem *= @sprintf("_si%.3f", kv.si))
    end
    chunk === nothing || (stem *= @sprintf("_chunk%d", chunk))
    return joinpath(@__DIR__, "..", "output", "prob_feasibility", stem * ".csv")
end

function _parse_args(args)
    length(args) ≥ 6 || error(
        "Usage: prob_feasibility_cell.jl <ensemble> <n> <d> <K> <seed> <p> " *
        "[key=value ...] [output_path]")
    ensemble = String(args[1])
    ensemble in ENSEMBLES ||
        error("unknown ensemble $(ensemble); choose one of $(ENSEMBLES)")
    n    = parse(Int,     args[2]);  n ≥ 1 || error("n must be ≥ 1")
    d    = parse(Int,     args[3]);  d ≥ 1 || error("d must be ≥ 1")
    K    = parse(Int,     args[4]);  K ≥ 1 || error("K must be ≥ 1")
    seed = parse(Int,     args[5])
    p    = parse(Float64, args[6]);  0 ≤ p ≤ 1 || error("p must be in [0,1], got $p")
    kv, out = _parse_tail(args[7:end], ensemble)
    output_path = out === nothing ? _default_out(ensemble, n, d, p, kv) : out
    return (; ensemble, n, d, K, seed, p, kv, output_path)
end

# Sidecar path for the per-trial rows: same basename, sibling directory
# (output/prob_feasibility/x.csv → output/prob_feasibility_trials/x.csv).
# `abspath` so a bare filename cannot produce an empty path component.
function _trials_path(output_path)
    dir = dirname(abspath(output_path))
    return joinpath(dirname(dir), basename(dir) * "_trials", basename(output_path))
end

# Atomic write so that a SLURM kill mid-write leaves no partial CSV that the
# merge step would happily concatenate.
function _write_atomic(path::AbstractString, df::DataFrame)
    mkpath(dirname(path))
    tmp = path * ".tmp"
    CSV.write(tmp, df)
    mv(tmp, path; force = true)
    return path
end

"""
    run_cell(cfg) -> NamedTuple

Compute one cell and write both CSVs (per-trial sidecar first, aggregate
second). `cfg` is the NamedTuple `_parse_args` returns.

Split out of `main` so `sign_bias_block.jl` can run many cells in one
process: HomotopyContinuation's codegen is per-system, so at fixed `(n, d)`
the first call costs tens of seconds and every later one costs well under a
second. Everything that fixes a cell's identity lives here — schedule
construction, naming, schema, atomic write, and the fresh
`MersenneTwister(seed)` that makes sibling cells share a stream — so the
two drivers cannot drift.
"""
function run_cell(cfg)
    schedule = build_schedule(cfg.ensemble, cfg.p, cfg.kv)

    @info "prob_feasibility_cell" ensemble=cfg.ensemble n=cfg.n d=cfg.d K=cfg.K seed=cfg.seed p=cfg.p bg=cfg.kv.bg bi=cfg.kv.bi mg=cfg.kv.mg mi=cfg.kv.mi threads=Threads.nthreads()

    rng = MersenneTwister(cfg.seed)
    t0  = time()
    r   = prob_feasibility(cfg.n, cfg.d;
                           variance_schedule = schedule,
                           trials            = cfg.K,
                           rng               = rng)
    dt  = time() - t0

    @info @sprintf("(%s, n=%d, d=%d, p=%.2f) P=%.4f ± %.4f  n_feas=%d/%d  (%.1fs, %d threads)",
                   cfg.ensemble, cfg.n, cfg.d, cfg.p, r.probability, r.se,
                   r.n_feasible, cfg.K, dt, Threads.nthreads())

    # The sign/mean/scale columns are emitted for every ensemble (at their
    # identity values on the dense ones) so the merge group key has a
    # uniform schema and new runs never carry `missing`. `signed` at
    # (0, 0) stays a distinct row from `taylor` because `:ensemble` differs.
    df = DataFrame(
        ensemble    = [cfg.ensemble],
        n           = [cfg.n],
        d           = [cfg.d],
        p           = [cfg.p],
        b_growth    = [cfg.kv.bg],
        b_inter     = [cfg.kv.bi],
        mu_growth   = [cfg.kv.mg],
        mu_inter    = [cfg.kv.mi],
        s_growth    = [cfg.kv.sg],
        s_inter     = [cfg.kv.si],
        K           = [cfg.K],
        seed        = [cfg.seed],
        probability = [r.probability],
        se          = [r.se],
        n_feasible  = [r.n_feasible],
        threads     = [Threads.nthreads()],
        seconds     = [dt],
    )

    # Per-trial rows, long format. Deliberately NOT a digit string in a
    # column of the aggregate: a 300-character run of 0/1 is read back as a
    # number by any type-inferring reader, which silently eats leading zeros
    # and overflows to a float — losing precisely the data this file exists
    # to keep. One row per trial has no such failure mode.
    #
    # (n, d, seed, trial) is the join key for a paired comparison: under the
    # CRN seed policy sibling (bg, bi) cells at one (n, d) share the seed, so
    # equal keys mean the same underlying coefficient draw.
    trials_df = DataFrame(
        ensemble  = fill(cfg.ensemble, cfg.K),
        n         = fill(cfg.n, cfg.K),
        d         = fill(cfg.d, cfg.K),
        p         = fill(cfg.p, cfg.K),
        b_growth  = fill(cfg.kv.bg, cfg.K),
        b_inter   = fill(cfg.kv.bi, cfg.K),
        mu_growth = fill(cfg.kv.mg, cfg.K),
        mu_inter  = fill(cfg.kv.mi, cfg.K),
        s_growth  = fill(cfg.kv.sg, cfg.K),
        s_inter   = fill(cfg.kv.si, cfg.K),
        seed      = fill(cfg.seed, cfg.K),
        trial     = 1:cfg.K,
        feasible  = Int.(r.indicators),
    )

    # Sidecar first: the resume logic keys on the aggregate, so writing it
    # last means "aggregate exists" implies "trials exist".
    trials_path = _trials_path(cfg.output_path)
    _write_atomic(trials_path, trials_df)
    _write_atomic(cfg.output_path, df)
    @info "wrote $(cfg.output_path)"
    @info "wrote $(trials_path)"

    return (; probability = r.probability, se = r.se, n_feasible = r.n_feasible,
              seconds = dt, output_path = cfg.output_path, trials_path)
end

function main()
    run_cell(_parse_args(ARGS))
    return nothing
end

# Program entry only. `sign_bias_block.jl` `include`s this file to reuse
# `run_cell`; without the guard that include would immediately run a cell
# parsed from the block driver's own ARGS.
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
