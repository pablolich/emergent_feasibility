# scripts/sign_bias_block.jl
#
# One-process driver for every sign-bias cell at a FIXED (n, d) — the inner
# loop of `sweep_sign_bias_grid.sh`, moved out of shell.
#
# WHY. HomotopyContinuation compiles per system, not once per process, so
# the first `prob_feasibility(n, d)` call in a process pays a codegen bill
# and every later call at the SAME (n, d) does not. Measured on the laptop
# (22 threads), first call vs. repeat:
#
#     (3, 3)   4.7 s → 0.0 s
#     (4, 4)  42.6 s → 0.5 s
#     (4, 5)  17.1 s → 2.0 s
#
# A cell whose K trials cost a few seconds therefore spent ~55 s of its
# ~56 s wall time on startup: Julia load, codegen, start system. One process
# per cell paid that 225 times over the n, d ≤ 5 grid — ~2.8 h of a ~3.9 h
# run. One process per (n, d) block pays it 25 times, ~23 min.
#
# Not one process for the whole grid: the (n, d)-independent part of the
# compile (~35 s of that first 42.6 s) would then be paid once instead of 25
# times, worth a further ~15 min — but a segfault or an OOM inside the
# solver takes the process down and `try`/`catch` contains neither. Scoping
# a process to one block caps the blast radius of that at nine cells, which
# `sweep_sign_bias_grid.sh` then reports and steps over.
#
# BIT-FOR-BIT IDENTICAL to running the same cells through
# `prob_feasibility_cell.jl`. Each cell builds its own
# `MersenneTwister(seed)` inside `run_cell`, and `_draw_params` draws every
# parameter serially before the threaded K-loop, so neither the sharing of a
# process nor the thread count enters the stream. That equivalence is the
# whole point: the CRN pairing across the grid is defined by sibling cells
# folding the same Gaussian draws, and a driver that leaked stream state
# from one cell into the next would destroy it silently.
#
# CLI:
#   julia --project=. -t auto scripts/sign_bias_block.jl \
#       <n> <d> <K> <seed> <p> <chunk> [bg=...] [bi=...] [mg=...] [mi=...]
#       [sg=...] [si=...]
#
#   n, d, K       positive integers
#   seed          ONE seed for the whole block — the CRN policy. Sibling
#                 cells must fold the same draws, so the seed is a function
#                 of (n, d, chunk) only; choosing it is the caller's job
#                 (see `sweep_sign_bias_grid.sh`).
#   p             connectance; inert for `signed` (no Bernoulli mask) but
#                 positional so the CLI shape matches the cell script.
#   chunk         chunk index, tagged into the filename as `_chunk<c>`.
#   key=value     bg / bi (sign bias on the growth term and on the
#                 interactions; competition is NEGATIVE bi), mg / mi (mean
#                 shift in units of σ) and sg / si (scale on σ, > 0). Each
#                 takes a COMMA-SEPARATED LIST and defaults to the single
#                 value its knob takes in KV_DEFAULTS (0.0 for a bias or a
#                 mean, 1.0 for a scale); the block is their product, in
#                 KV_DEFAULTS order, bg outermost and si innermost. Unknown
#                 keys error, as in the cell script.
#
# Example — Experiment A's 3×3 grid at (n, d) = (4, 4), K = 300, chunk 0:
#   julia --project=. -t auto scripts/sign_bias_block.jl \
#       4 4 300 20264825 0.00 0 bg=0.0,0.5,1.0 bi=0.0,-0.5,-1.0
#
# Writes the same two files per cell as `prob_feasibility_cell.jl`, at the
# same paths. A cell whose aggregate CSV already exists is skipped, so an
# interrupted block resumes; the sidecar is written first, so the aggregate's
# existence implies the sidecar's.
#
# Threads: `julia -t N`. `prob_feasibility` parallelises the K trials.

# Reuses `run_cell` and with it the schedule construction, cell naming, CSV
# schema and atomic write. The guard at the foot of that file keeps its
# `main()` from running on include.
include(joinpath(@__DIR__, "prob_feasibility_cell.jl"))

const ENSEMBLE = "signed"

# One comma-separated numeric list. Rejects an empty element rather than
# dropping it (a stray comma from joining a padded shell variable would
# otherwise silently shrink the grid) and rejects repeats (two equal values
# name one file, so the second would be "skipped" as already done).
function _parse_list(s::AbstractString, key::AbstractString)
    vals = Float64[]
    for part in split(s, ',')
        t = strip(part)
        isempty(t) && error("empty element in `$key=$s`")
        v = tryparse(Float64, t)
        v === nothing && error("`$key` expects numbers, got `$t`")
        push!(vals, v)
    end
    allunique(vals) || error("`$key` has repeated values: `$s`")
    return vals
end

function _parse_block_args(args)
    length(args) ≥ 6 || error(
        "Usage: sign_bias_block.jl <n> <d> <K> <seed> <p> <chunk> " *
        "[bg=...] [bi=...] [mg=...] [mi=...]")
    n     = parse(Int,     args[1]);  n ≥ 1     || error("n must be ≥ 1")
    d     = parse(Int,     args[2]);  d ≥ 1     || error("d must be ≥ 1")
    K     = parse(Int,     args[3]);  K ≥ 1     || error("K must be ≥ 1")
    seed  = parse(Int,     args[4])
    p     = parse(Float64, args[5]);  0 ≤ p ≤ 1 || error("p must be in [0,1], got $p")
    chunk = parse(Int,     args[6]);  chunk ≥ 0 || error("chunk must be ≥ 0")

    lists = Dict(k => [v] for (k, v) in pairs(KV_DEFAULTS))
    seen  = Set{Symbol}()
    for a in args[7:end]
        arg = String(a)
        occursin('=', arg) ||
            error("unexpected positional arg `$arg`; knobs are key=value")
        k, v = split(arg, '='; limit = 2)
        key  = Symbol(k)
        haskey(lists, key) ||
            error("unknown key `$k`; known keys: $(join(keys(KV_DEFAULTS), ", "))")
        key in seen && error("key `$k` given more than once")
        push!(seen, key)
        lists[key] = _parse_list(v, k)
    end
    return (; n, d, K, seed, p, chunk, lists)
end

# Expand the knob lists into the block's cells, validated and named up
# front. Fail-fast: an out-of-range bias or a name collision surfaces before
# the first solve rather than hours into the block.
function _block_cells(blk)
    cfgs = NamedTuple[]
    # The product runs over every knob in KV_DEFAULTS, in its declared
    # order. Naming them explicitly here is what broke when the scale slot
    # was added, so the loop is driven by the knob table instead: a new
    # knob lands in the product, the validator and the cell name at once,
    # rather than being silently dropped from the sweep.
    # `Iterators.product` varies its FIRST axis fastest, so feed it reversed
    # to keep the documented nesting (first knob outermost, last innermost)
    # and un-reverse each combo before it is named.
    axes = [blk.lists[k] for k in keys(KV_DEFAULTS)]
    for combo in Iterators.product(reverse(axes)...)
        kv = _validate_kv((; zip(keys(KV_DEFAULTS), reverse(combo))...))
        push!(cfgs, (; ensemble = ENSEMBLE, blk.n, blk.d, blk.K, blk.seed, blk.p, kv,
                       output_path = _default_out(ENSEMBLE, blk.n, blk.d, blk.p, kv;
                                                  chunk = blk.chunk)))
    end
    # `_default_out` drops a zero mean tag, so distinct knobs can in principle
    # share a name (0.0 and -0.0 are both "zero" but pass `allunique`). One
    # cell overwriting another's CSV is unrecoverable after the fact.
    allunique(c.output_path for c in cfgs) ||
        error("knob lists produce colliding cell filenames")
    return cfgs
end

"""
    run_cells(cfgs, label) -> n_failed

Run a prepared list of cells in this process: per-cell resume skip,
progress line with ETC, per-cell failure containment. `label` names the
block in the closing summary.

Split out of `run_block` so a sibling driver whose cells are an explicit
list rather than a knob product (`moment_matched_block.jl`, Experiment B)
reuses this loop, and with it the same resume, progress and containment
semantics. The cells themselves are still named by `_default_out` and run
by `run_cell` whichever driver assembled the list, so naming, CSV schema
and the per-cell `MersenneTwister` keep their single definition.
"""
function run_cells(cfgs, label::AbstractString)
    N = length(cfgs)

    t_start = time()
    t_cell  = NaN      # wall time of the last COMPLETED cell
    ran = skipped = failed = 0

    for (i, cfg) in enumerate(cfgs)
        tag = basename(cfg.output_path)
        if isfile(cfg.output_path)
            skipped += 1
            println(stdout, "[$i/$N] $tag exists — skipping")
            flush(stdout)
            continue
        end
        # Project from the LAST completed cell, not the mean: the first cell
        # of a block carries the whole codegen and would inflate every
        # subsequent estimate. SLURM block-buffers redirected output, so the
        # flush is what makes this visible while the block is still running.
        etc = isnan(t_cell) ? "?" : @sprintf("%.0fs", t_cell * (N - i + 1))
        println(stdout, @sprintf("[%d/%d] %s  (elapsed %.0fs, ETC %s)",
                                 i, N, tag, time() - t_start, etc))
        flush(stdout)

        t0 = time()
        try
            run_cell(cfg)
            ran   += 1
            t_cell = time() - t0
        catch e
            # One bad cell must not cost the rest of the block; the driver
            # reports the nonzero exit and re-running retries only what is
            # missing. This cannot catch a segfault or an OOM — that is why
            # the process is scoped to a single block.
            failed += 1
            @error "cell failed" cell=tag exception=(e, catch_backtrace())
            flush(stderr)
        end
    end

    println(stdout, @sprintf("%s: %d run, %d skipped, %d failed in %.0fs",
                             label, ran, skipped, failed, time() - t_start))
    flush(stdout)
    return failed
end

function run_block(blk)
    cfgs = _block_cells(blk)
    @info "sign_bias_block" n=blk.n d=blk.d K=blk.K seed=blk.seed p=blk.p chunk=blk.chunk cells=length(cfgs) threads=Threads.nthreads()
    return run_cells(cfgs, @sprintf("block n=%d d=%d chunk=%d",
                                    blk.n, blk.d, blk.chunk))
end

# Program entry only. `moment_matched_block.jl` `include`s this file to
# reuse `run_cells`; without the guard that include would immediately run a
# sign-bias block parsed from Experiment B's own ARGS.
if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    exit(run_block(_parse_block_args(ARGS)) == 0 ? 0 : 1)
end
