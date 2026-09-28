# scripts/selfreg_cell.jl
#
# One (n, d) cell of the self-regulation triage. Builds the parametric KSS
# system ONCE, solves a generic complex start ONCE, then sweeps the bbar grid
# reusing that start for every bbar and replicate (bbar only shifts the
# deterministic target-parameter means — see src/selfreg.jl). Full root
# ENUMERATION per trial (no stop_early_cb): counts real / feasible / stable
# roots and, per feasible root, the community-matrix spectral abscissa.
#
# This is the atomic, restartable unit for the workstation sweep AND the
# Midway SLURM array (mirror of prob_feasibility_cell.jl).
#
# CLI:
#   julia --project=. -t auto scripts/selfreg_cell.jl <n> <d> <K> <seed> [out_dir]
#
# Writes two per-cell CSVs into <out_dir> (default output/selfreg_cells/):
#   selfreg_trials_n<n>_d<d>_seed<seed>.csv  — one row per (bbar, replicate)
#   selfreg_roots_n<n>_d<d>_seed<seed>.csv   — one row per feasible root
# Atomic writes; if BOTH already exist the cell is skipped (re-run safe).
# Pool passes by re-running with a different seed; merge_selfreg.jl aggregates.
#
# bbar grid per cell: fixed {0, 0.5, 1, 2, 4}  ∪  c·√n for c ∈ {0.5, 1, 2}.
# Numeric duplicates (n a perfect square) are solved once and tagged with both
# family memberships (in_fixed_grid, c_scaled).
#
# d = 1 is admissible and runs the bbar = 0 row ONLY: a linear system has no
# x_i^2 coefficient, so the knob has nothing to load and `self_quadratic_slots`
# rightly refuses. The cell is then plain KSS with the full enumeration and the
# stability pass — which is the pairwise-GLV reference point for R3.1, and the
# only reason this script accepts d = 1 at all.
#
# Reproducibility: the complex start and all K coefficient draws are drawn
# serially from MersenneTwister(seed) BEFORE the threaded solve loop, and the
# SAME K draws are reused across every bbar (common random numbers), so the
# bbar-trend is a paired comparison and the result is thread-count-independent.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using Random, Statistics, Printf, Logging, LinearAlgebra
using DataFrames, CSV
using HomotopyContinuation
using RandomZooHOI

const REAL_TOL = 1e-8
const POS_TOL  = 1e-8
const EIG_TOL  = 1e-8

function _parse_args(args)
    length(args) ≥ 4 ||
        error("Usage: selfreg_cell.jl <n> <d> <K> <seed> [out_dir]")
    n    = parse(Int, args[1]); n ≥ 1 || error("n ≥ 1")
    d    = parse(Int, args[2]); d ≥ 1 || error("d ≥ 1")
    K    = parse(Int, args[3]); K ≥ 1 || error("K ≥ 1")
    seed = parse(Int, args[4])
    out_dir = length(args) ≥ 5 ? String(args[5]) :
              joinpath(@__DIR__, "..", "output", "selfreg_cells")
    return (; n, d, K, seed, out_dir)
end

# bbar specs: dedup numeric value, tag fixed-grid / scaled-family membership.
function bbar_specs(n::Int, d::Int)
    d ≥ 2 || return NamedTuple[(; bbar = 0.0, in_fixed_grid = true, c_scaled = missing)]
    fixed  = [0.0, 0.5, 1.0, 2.0, 4.0]
    cs     = [0.5, 1.0, 2.0]
    scaled = [(c, c * sqrt(n)) for c in cs]            # (c, value)
    vals   = sort(unique(vcat(fixed, [v for (_, v) in scaled])))
    specs  = NamedTuple[]
    for v in vals
        in_fixed = any(==(v), fixed)
        c = missing
        for (cc, sv) in scaled
            sv == v && (c = cc)                         # exact: vals built from these floats
        end
        push!(specs, (; bbar = v, in_fixed_grid = in_fixed, c_scaled = c))
    end
    return specs
end

# Robust complex start: total-degree should give exactly d^n paths; retry a
# couple of fresh starts if any path is lost, keep the most complete.
function complex_start(F, m_par, expected, rng)
    best_p = randn(rng, ComplexF64, m_par)
    best_s = solutions(HomotopyContinuation.solve(F; target_parameters = best_p,
                start_system = :total_degree, show_progress = false))
    for _ in 1:3
        length(best_s) ≥ expected && break
        p = randn(rng, ComplexF64, m_par)
        s = solutions(HomotopyContinuation.solve(F; target_parameters = p,
                start_system = :total_degree, show_progress = false))
        length(s) > length(best_s) && ((best_p, best_s) = (p, s))
    end
    return best_p, best_s
end

function main()
    cfg = _parse_args(ARGS)
    n, d, K, seed = cfg.n, cfg.d, cfg.K, cfg.seed
    mkpath(cfg.out_dir)
    trials_path = joinpath(cfg.out_dir, @sprintf("selfreg_trials_n%d_d%d_seed%d.csv", n, d, seed))
    roots_path  = joinpath(cfg.out_dir, @sprintf("selfreg_roots_n%d_d%d_seed%d.csv",  n, d, seed))
    if isfile(trials_path) && isfile(roots_path)
        @info "cell already done — skipping" trials_path roots_path
        return
    end

    @info "selfreg_cell start" n d K seed threads=Threads.nthreads()
    t_cell = time()

    if d ≥ 2
        F, σs, p_keep, signs, dists, slots = sample_selfreg_parametric(n, d)
    else
        F, σs, p_keep, signs, dists, _ = sample_kss_parametric(n, d)
        slots = Int[]                       # no quadratic term to load
    end
    m_par = length(σs)
    # The self-reg baseline is plain KSS: dense, gaussian, untruncated.
    @assert all(isone, p_keep)  "self-reg baseline must be dense KSS (p_keep all 1)"
    @assert all(iszero, signs)  "self-reg baseline must be untruncated (signs all 0)"
    @assert all(==(:gaussian), dists) "self-reg baseline must be gaussian"

    rng = MersenneTwister(seed)
    p_start, sols_start = complex_start(F, m_par, d^n, rng)
    n_start = length(sols_start)
    n_start == d^n || @warn "complex start lost paths" n_start expected=d^n
    @info @sprintf("complex start: %d / %d paths (%.1fs)", n_start, d^n, time() - t_cell)

    # Common random numbers: K coefficient draws, shared across all bbar.
    gs = [randn(rng, m_par) for _ in 1:K]

    # EXTRA_BBAR="8,16,32" REPLACES the default grid with those bbar values
    # (extension pass: probe the large-bbar stabilizing regime the scaling
    # b̄* ~ n·d predicts, which the default grid ≤4 under-samples). Run with a
    # DIFFERENT seed than the baseline so the merge pools by (n,d,bbar) without
    # filename collision. Tagged in_fixed_grid so the bbar panels include them.
    extra = get(ENV, "EXTRA_BBAR", "")
    specs = isempty(extra) ? bbar_specs(n, d) :
        [(; bbar = parse(Float64, strip(v)), in_fixed_grid = true, c_scaled = missing)
         for v in split(extra, ",") if !isempty(strip(v))]
    @info "bbar grid" values=[s.bbar for s in specs] extra=isempty(extra) ? "(default)" : extra

    trial_rows = NamedTuple[]
    root_rows  = NamedTuple[]

    for spec in specs
        bbar = spec.bbar
        means = selfreg_means(m_par, slots, bbar)
        targets = [means .+ gs[k] .* σs for k in 1:K]

        real_counts = zeros(Int, K)
        proots      = Vector{Vector{Vector{Float64}}}(undef, K)

        t_b = time()
        Threads.@threads for k in 1:K
            R = HomotopyContinuation.solve(F, sols_start;
                    start_parameters = p_start, target_parameters = targets[k],
                    show_progress = false, threading = false)
            real_counts[k] = count_real(R; tol = REAL_TOL)
            proots[k]      = positive_roots(R; tol = POS_TOL)
        end

        # Serial exact-stability post-pass (cheap: ~µs-scale jacobian per root).
        for k in 1:K
            np = length(proots[k]); ns = 0; nsi = 0
            for (rid, x) in enumerate(proots[k])
                M  = community_matrix(F, x, targets[k])
                mr = max_real_eig(M)
                st = mr < -EIG_TOL
                it = minimum(x) > POS_TOL
                st && (ns += 1); (st && it) && (nsi += 1)
                push!(root_rows, (; n, d, bbar,
                    in_fixed_grid = spec.in_fixed_grid, c_scaled = spec.c_scaled,
                    seed, replicate = k, root_id = rid,
                    lambda = norm(x), min_coord = minimum(x),
                    max_re_eig = mr, is_stable = st, is_interior = it))
            end
            push!(trial_rows, (; n, d, bbar,
                in_fixed_grid = spec.in_fixed_grid, c_scaled = spec.c_scaled,
                seed, replicate = k,
                N_R = real_counts[k], N_plus = np, N_stab = ns, N_stab_interior = nsi))
        end

        mNR = mean(real_counts); mNp = mean(length.(proots))
        nstab = sum(r.N_stab for r in trial_rows if r.bbar == bbar)
        @info @sprintf("bbar=%.4f | N_R=%.3f (√d^n=%.3f) | N_+=%.4f ((√d/2)^n=%.4f) | split=%.4f (2^-n=%.4f) | ΣN_stab=%d | %.1fs",
            bbar, mNR, sqrt(d)^n, mNp, (sqrt(d)/2)^n,
            mNp / mNR, 2.0^(-n), nstab, time() - t_b)
    end

    # Atomic writes (a kill mid-write leaves no partial CSV for the merge).
    function _write(path, df)
        tmp = path * ".tmp"
        CSV.write(tmp, df)
        mv(tmp, path; force = true)
    end
    # Explicit empty-schema DataFrame so a cell with no feasible roots still
    # writes a header-only CSV that the merge can concatenate.
    empty_roots = DataFrame(n = Int[], d = Int[], bbar = Float64[],
        in_fixed_grid = Bool[], c_scaled = Union{Missing,Float64}[],
        seed = Int[], replicate = Int[], root_id = Int[], lambda = Float64[],
        min_coord = Float64[], max_re_eig = Float64[],
        is_stable = Bool[], is_interior = Bool[])
    _write(trials_path, DataFrame(trial_rows))
    _write(roots_path, isempty(root_rows) ? empty_roots : DataFrame(root_rows))

    @info @sprintf("cell done (n=%d, d=%d): %d trial rows, %d root rows in %.1fs",
                   n, d, length(trial_rows), length(root_rows), time() - t_cell)
    @info "wrote" trials_path roots_path
end

main()
