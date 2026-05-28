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
#   julia --project=. scripts/prob_feasibility_cell.jl <ensemble> <n> <d> <K> <seed> <p> [output_path]
#
# Args:
#   ensemble      "kss" | "taylor" | "truncated" | "sparse" | "uniform" | "taylor05" (selects the
#                 variance schedule).
#   n, d, K, seed positive integers
#   p             connectance in [0,1]; only consumed by "sparse" (ignored
#                 for kss/taylor/truncated/uniform/taylor05 but still required positionally
#                 so the CLI shape is uniform across ensembles).
#   output_path   defaults to
#                   output/prob_feasibility/<ensemble>_n<n>_d<d>_p<p>.csv
#
# Threads: set with `julia -t N` or JULIA_NUM_THREADS. The fast-path
# `prob_feasibility(n, d)` parallelises the K Monte Carlo trials across
# those threads.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Random, Printf, Logging
using DataFrames, CSV
using RandomZooHOI

const ENSEMBLES = ("kss", "taylor", "truncated", "sparse", "uniform", "taylor05")

# Build a `variance_schedule` for the chosen ensemble at the given p.
# Dense ensembles ignore p; sparse uses it for the per-(i, l) Bernoulli mask.
function build_schedule(name::AbstractString, p::Real)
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
    else
        error("unknown ensemble $(name); choose one of $(ENSEMBLES)")
    end
end

function _parse_args(args)
    length(args) ≥ 6 || error(
        "Usage: prob_feasibility_cell.jl <ensemble> <n> <d> <K> <seed> <p> [output_path]")
    ensemble = String(args[1])
    ensemble in ENSEMBLES ||
        error("unknown ensemble $(ensemble); choose one of $(ENSEMBLES)")
    n    = parse(Int,     args[2]);  n ≥ 1 || error("n must be ≥ 1")
    d    = parse(Int,     args[3]);  d ≥ 1 || error("d must be ≥ 1")
    K    = parse(Int,     args[4]);  K ≥ 1 || error("K must be ≥ 1")
    seed = parse(Int,     args[5])
    p    = parse(Float64, args[6]);  0 ≤ p ≤ 1 || error("p must be in [0,1], got $p")
    default_out = joinpath(@__DIR__, "..", "output", "prob_feasibility",
                           @sprintf("%s_n%d_d%d_p%.2f.csv", ensemble, n, d, p))
    output_path = length(args) ≥ 7 ? String(args[7]) : default_out
    return (; ensemble, n, d, K, seed, p, output_path)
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

function main()
    cfg      = _parse_args(ARGS)
    schedule = build_schedule(cfg.ensemble, cfg.p)

    @info "prob_feasibility_cell" ensemble=cfg.ensemble n=cfg.n d=cfg.d K=cfg.K seed=cfg.seed p=cfg.p threads=Threads.nthreads()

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

    df = DataFrame(
        ensemble    = [cfg.ensemble],
        n           = [cfg.n],
        d           = [cfg.d],
        p           = [cfg.p],
        K           = [cfg.K],
        seed        = [cfg.seed],
        probability = [r.probability],
        se          = [r.se],
        n_feasible  = [r.n_feasible],
        threads     = [Threads.nthreads()],
        seconds     = [dt],
    )
    _write_atomic(cfg.output_path, df)
    @info "wrote $(cfg.output_path)"
end

main()
