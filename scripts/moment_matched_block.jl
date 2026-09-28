# scripts/moment_matched_block.jl
#
# Experiment B (R3.3): the four moment-matched cells at a FIXED (n, d), in
# ONE process — the inner loop of `sweep_moment_matched.sh`.
#
# THE DESIGN. Experiment A (R2.4) sweeps the interaction sign bias and
# watches the feasibility transition switch off as competition saturates.
# That leaves two explanations entangled, because folding a coefficient
# onto a half-line changes two things at once: its MEAN (E[a] = σ·m with
# m = b·E|z| ≠ 0) and its SHAPE (a skewed half-normal in place of a
# symmetric Gaussian). Experiment B is the 2 × 2 that separates them, with
# E[a²] = σ² in every cell:
#
#                      symmetric              skewed (folded)
#     E[a] = 0         C1  baseline           C4  ← decisive
#     E[a] = σm        C3                     C2  (= A's (0, b) cell)
#
# Read the four P_f values as a factorial: if they track the ROW the
# transition is driven by the mean, if they track the COLUMN it is driven
# by the shape. C4 is the cell that only exists because of `s_inter` —
# recentring a fold without rescaling leaves E[a²] = σ²(1 − m²) = 0.363 σ²
# at b = −1, so an un-rescaled C4 would move the variance and the sign
# structure together, which is the one confound this grid is built to
# exclude.
#
# The knobs come from `fold_moments(b)`, never from typed-in constants, and
# `_check_moments` re-derives every cell's first two moments from the specs
# the sampler will actually emit and refuses to start if any cell has left
# E[a²] = σ². Cheap (pure spec algebra, no solver) and worth it: a cell that
# silently moved its variance is indistinguishable from a real effect once
# it is on disk.
#
# COMMON RANDOM NUMBERS, shared with Experiment A. The seed is a function of
# (n, d, chunk) only, exactly as in `sweep_sign_bias_grid.sh`, so C1 and C2
# ARE A's (bg = 0, bi = 0) and (bg = 0, bi = b) cells — same schedule, same
# filename, same seed. Under A's master seed they are already on disk and
# the block computes only C3 and C4. Every cell here is unbiased or
# SATURATED, so none takes `_apply_sign`'s extra `rand`: all four fold the
# same Gaussian draws and the 2 × 2 is read as paired differences. A partial
# `|b| < 1` would break that (warned about below).
#
# One process per (n, d) block, for the reason set out in
# `sign_bias_block.jl`: HomotopyContinuation's codegen is per system, and a
# block-scoped process caps the blast radius of a segfault at four cells.
#
# CLI:
#   julia --project=. -t auto scripts/moment_matched_block.jl \
#       <n> <d> <K> <seed> <p> <chunk> [b=-1.0]
#
#   n, d, K       positive integers
#   seed          ONE seed for the whole block — the CRN policy; a function
#                 of (n, d, chunk) only. Choosing it is the caller's job.
#   p             connectance; inert for `signed` but positional so the CLI
#                 shape matches the other drivers.
#   chunk         chunk index, tagged into the filename as `_chunk<c>`.
#   b             interaction sign bias the quartet is built around.
#                 NEGATIVE is competition; defaults to −1.0 (saturated).
#
# Example — Experiment B at (n, d) = (4, 4), K = 300, chunk 0:
#   julia --project=. -t auto scripts/moment_matched_block.jl \
#       4 4 300 24300825 0.00 0
#
# Writes the same two files per cell as `prob_feasibility_cell.jl`, at the
# same paths, and skips cells already on disk.
#
# Threads: `julia -t N`. `prob_feasibility` parallelises the K trials.

# Reuses `run_cells` (resume, progress, failure containment) and, through
# it, `run_cell` — schedule construction, cell naming, CSV schema, atomic
# write and the per-cell `MersenneTwister`. The guards at the foot of that
# file and of `prob_feasibility_cell.jl` keep their entry points from
# firing on include.
include(joinpath(@__DIR__, "sign_bias_block.jl"))

# Full knob tuple: KV_DEFAULTS with the named slots overlaid. `merge` keeps
# KV_DEFAULTS' order (every key already exists there), which `_default_out`
# and `_validate_kv` both rely on.
_kv(; over...) = _validate_kv(merge(KV_DEFAULTS, values(over)))

"""
    r33_cells(b; dist = :gaussian) -> Vector

Experiment B's 2 × 2 as `(id, mean, shape, kv)` rows, built from
`fold_moments(b)`. All four sit at `E[a²] = σ²`; they differ only in
whether the interaction coefficients carry a mean and whether they are
folded. The growth term is left untouched in every cell — this experiment
varies the interaction slot alone.
"""
function r33_cells(b::Real; dist::Symbol = :gaussian)
    m, c = fold_moments(b; dist = dist)
    return [
        (id = "C1", mean = "0",   shape = "symmetric", kv = _kv()),
        (id = "C2", mean = "σm",  shape = "skewed",    kv = _kv(bi = Float64(b))),
        (id = "C3", mean = "σm",  shape = "symmetric", kv = _kv(mi = m / c, si = c)),
        (id = "C4", mean = "0",   shape = "skewed",
                                  kv = _kv(bi = Float64(b), mi = -m, si = 1 / c)),
    ]
end

# First two moments of one coefficient, from the spec the sampler will
# emit. For a = σ_eff·(z′ + μ_u) with z′ the folded unit draw
# (E[z′] = m, E[z′²] = 1) and μ_u = μ/σ_eff the standardised shift:
#     E[a]  = σ_eff (m + μ_u)
#     E[a²] = σ_eff² (1 + 2 μ_u m + μ_u²)
function _spec_moments(sched, d, l)
    σ², _, sgn, dist, μ = RandomZooHOI._draw_spec(sched, d, l, 1)
    σe = sqrt(σ²)
    μu = iszero(σe) ? 0.0 : μ / σe
    m  = first(fold_moments(sgn; dist = dist))
    return (mean = σe * (m + μu), sec = σ² * (1 + 2 * μu * m + μu^2))
end

# Fail-fast guard on the invariant the whole comparison rests on: every
# cell must sit at the C1 baseline's E[a²] at every multi-index, so a
# difference in P_f cannot be a difference in variance wearing a sign
# structure's clothes. Schedules are built through `build_schedule`, the
# same path `run_cell` takes, so what is checked is what will be sampled.
# One representative multi-index per total degree suffices: the wrappers
# key on `sum(l)` and the reference is taken from the same `l`.
function _check_moments(cells, n, d; rtol = 1e-10)
    ref = build_schedule(ENSEMBLE, 0.0, KV_DEFAULTS)     # C1 — the base ensemble
    for k in 0:d
        l = [k; zeros(Int, n - 1)]
        σ²_ref, = RandomZooHOI._draw_spec(ref, d, l, 1)
        for cell in cells
            mom = _spec_moments(build_schedule(ENSEMBLE, 0.0, cell.kv), d, l)
            # `@sprintf` needs a literal format, and this message wants two
            # lines of it; interpolation keeps it one expression.
            isapprox(mom.sec, σ²_ref; rtol = rtol) || error(
                "$(cell.id) is off the moment target at |l| = $k: " *
                "E[a²] = $(mom.sec), σ² = $(σ²_ref), ratio $(mom.sec / σ²_ref) " *
                "— the cells are not second-moment-equivalent")
        end
    end
    return nothing
end

function _parse_r33_args(args)
    length(args) ≥ 6 || error(
        "Usage: moment_matched_block.jl <n> <d> <K> <seed> <p> <chunk> [b=-1.0]")
    n     = parse(Int,     args[1]);  n ≥ 1     || error("n must be ≥ 1")
    d     = parse(Int,     args[2]);  d ≥ 1     || error("d must be ≥ 1")
    K     = parse(Int,     args[3]);  K ≥ 1     || error("K must be ≥ 1")
    seed  = parse(Int,     args[4])
    p     = parse(Float64, args[5]);  0 ≤ p ≤ 1 || error("p must be in [0,1], got $p")
    chunk = parse(Int,     args[6]);  chunk ≥ 0 || error("chunk must be ≥ 0")

    b    = -1.0                              # saturated competition, the default
    seen = false
    for a in args[7:end]
        arg = String(a)
        occursin('=', arg) ||
            error("unexpected positional arg `$arg`; the only knob is b=<bias>")
        k, v = split(arg, '='; limit = 2)
        k == "b" || error("unknown key `$k`; Experiment B's only knob is `b`, " *
                          "the interaction sign bias the quartet is built around")
        seen && error("key `b` given more than once")
        seen = true
        val = tryparse(Float64, v)
        val === nothing && error("`b` expects a number, got `$v`")
        b = val
    end
    -1 ≤ b ≤ 1 || error("b must be in [-1, 1], got $b")
    # b = 0 folds nothing, so C2 collapses onto C1 and C4 onto C3 — two
    # duplicate names, and a 2 × 2 with no shape axis.
    iszero(b) && error("b = 0 leaves no shape axis: C2 collapses onto C1")
    return (; n, d, K, seed, p, chunk, b)
end

function run_r33_block(blk)
    cells = r33_cells(blk.b)
    _check_moments(cells, blk.n, blk.d)

    cfgs = [(; ensemble = ENSEMBLE, blk.n, blk.d, blk.K, blk.seed, blk.p, cell.kv,
               output_path = _default_out(ENSEMBLE, blk.n, blk.d, blk.p, cell.kv;
                                          chunk = blk.chunk))
            for cell in cells]
    # `_default_out` rounds the mean and scale tags, so two cells could in
    # principle round onto one name; one silently overwriting the other is
    # unrecoverable after the fact.
    allunique(c.output_path for c in cfgs) ||
        error("R3.3 cells produce colliding filenames at b = $(blk.b)")

    @info "moment_matched_block" n=blk.n d=blk.d K=blk.K seed=blk.seed p=blk.p chunk=blk.chunk b=blk.b cells=length(cfgs) threads=Threads.nthreads()
    # Log the design, so the run's own output records which cell is which
    # rather than leaving it to be reconstructed from the filenames.
    for (cell, cfg) in zip(cells, cfgs)
        println(stdout, @sprintf("  %s  mean=%-3s %-9s  bi=%+.3f mi=%+.4f si=%.4f  %s",
                                 cell.id, cell.mean, cell.shape,
                                 cell.kv.bi, cell.kv.mi, cell.kv.si,
                                 basename(cfg.output_path)))
    end
    # A partial fold takes the extra `rand` in `_apply_sign`, which shifts
    # every later draw: C2/C4 would then see a different stream from C1/C3
    # and the 2 × 2 would stop being paired. Still a valid experiment, just
    # a noisier one, so this warns rather than refuses.
    isone(abs(blk.b)) ||
        @warn "partial bias breaks the CRN pairing: C2/C4 consume an extra rand, C1/C3 do not" b=blk.b
    flush(stdout)

    return run_cells(cfgs, @sprintf("R3.3 block n=%d d=%d chunk=%d",
                                    blk.n, blk.d, blk.chunk))
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    exit(run_r33_block(_parse_r33_args(ARGS)) == 0 ? 0 : 1)
end
