#!/usr/bin/env bash
# scripts/sweep_sign_bias_grid.sh
#
# Experiment A (R2.4): the 3x3 (b_growth, b_inter) sign-bias grid at fixed
# (n, d), driven from `sign_bias_block.jl`.
#
#   (0, 0)   Taylor / KSS          -- transition present
#   (1, 0)   positive growth only
#   (0, -1)  competitive interactions only
#   (1, -1)  truncated             -- transition absent
#
# plus the five intermediate cells R2.4 asks for. Interaction bias is
# NEGATIVE throughout: positive b_inter is the all-mutualistic corner where
# P_f == 0 for reasons unrelated to sign symmetry.
#
# ONE JULIA PROCESS PER (n, d) BLOCK, not per cell. HomotopyContinuation
# compiles per system, so the first `prob_feasibility(n, d)` call in a
# process costs tens of seconds and every later call at that SAME (n, d)
# costs a fraction of one (measured: (4,4) 42.6 s then 0.5 s). A cell whose
# K trials take seconds was therefore ~55 s startup and ~1 s work, and the
# n,d<=5 grid spent ~2.8 h of its ~3.9 h on startup alone. Running a block's
# nine cells in one process pays the bill 25 times instead of 225, ~23 min.
# `sign_bias_block.jl` owns the inner loop, the per-cell skip and per-cell
# failure containment; this script chooses seeds and steps over blocks.
# Results are bit-for-bit what per-cell processes produced -- every cell
# still builds its own MersenneTwister inside `run_cell`.
#
# COMMON RANDOM NUMBERS. The seed is a function of (n, d, chunk) ONLY --
# never of the bias. This is the opposite of `sweep_prob_feasibility.sbatch`,
# which offsets by ensemble index to keep cells independent. Here every cell
# of a given (n, d) must share a stream: `_draw_params` folds signs as a pure
# transform of an already-drawn `g`, so trial k at (0, 0) and trial k at
# (1, -1) see the SAME Gaussian vector and differ only by the fold. The
# grid is read as differences between cells, and pairing removes most of the
# Monte Carlo noise from a difference -- which is why K = 300 suffices.
#
# Two limits on that pairing, both structural:
#   * Cells containing a partial bias (0 < |b| < 1) take the extra
#     `rand(rng, m_par)` branch in `_draw_params`, which shifts every
#     subsequent trial. So the four saturated corners are mutually paired and
#     the five interior cells are mutually paired, but corner-vs-interior is
#     not. (Nothing is wrong with those comparisons; they are merely
#     unpaired, i.e. as noisy as independent seeds would make them.)
#   * MersenneTwister streams carry no formal cross-version guarantee, and
#     the laptop is on a different Julia patch than Midway. A whole block now
#     runs in one process, so its nine cells cannot straddle two machines by
#     accident -- but a block INTERRUPTED partway and resumed elsewhere still
#     can. Finish an (n, d) block where you started it.
#
# Loop order is (n, d) outer, bias inner -- now structural, since the bias
# loop lives inside the block process. An interrupted run leaves whole
# (n, d) blocks finished rather than a partially-populated grid.
#
# Budget: n<=5, d<=5, K=300, nine cells per block ~= 1.5 h on the laptop
# (was ~3.9 h at one process per cell). If n = 6 is wanted later, wrap this
# in a sibling .sbatch rather than widening the 10,080-task feasibility array
# -- that array's resume logic is filename-based and renumbering it would
# break resumability.
#
# Usage:
#   scripts/sweep_sign_bias_grid.sh                     # defaults below
#   K=1000 N_VALUES="4 5" D_VALUES="4 5" scripts/sweep_sign_bias_grid.sh
#   DRY_RUN=1 scripts/sweep_sign_bias_grid.sh           # print, don't run
#   MG_VALUES="0.0 0.5" scripts/sweep_sign_bias_grid.sh # R3.3 mean axis
#
# Then: julia --project=. scripts/merge_prob_feasibility.jl

set -euo pipefail

cd "$(dirname "$0")/.."

N_VALUES=${N_VALUES:-"1 2 3 4 5"}
D_VALUES=${D_VALUES:-"1 2 3 4 5"}
BG_VALUES=${BG_VALUES:-"0.0 0.5 1.0"}
BI_VALUES=${BI_VALUES:-"0.0 -0.5 -1.0"}
# Mean shifts in units of sigma (R3.3). Off by default: Experiment A is the
# pure (b_growth, b_inter) grid.
MG_VALUES=${MG_VALUES:-"0.0"}
MI_VALUES=${MI_VALUES:-"0.0"}
K=${K:-300}
MASTER_SEED=${MASTER_SEED:-20260825}
CHUNK=${CHUNK:-0}
THREADS=${THREADS:-auto}
DRY_RUN=${DRY_RUN:-0}

# `p` is inert for `signed` (no Bernoulli mask) but still positional.
P=0.00

mkdir -p output/prob_feasibility

# Space-separated env vars -> the comma-separated lists the block driver
# takes. Unquoted expansion word-splits first, so padding or repeated spaces
# cannot produce an empty list element (which the driver rejects anyway).
join_csv()    { local IFS=','; echo "$*"; }
count_words() { echo $#; }

BG_LIST=$(join_csv $BG_VALUES)
BI_LIST=$(join_csv $BI_VALUES)
MG_LIST=$(join_csv $MG_VALUES)
MI_LIST=$(join_csv $MI_VALUES)

n_blocks=$(( $(count_words $N_VALUES) * $(count_words $D_VALUES) ))
n_cells=$((  $(count_words $BG_VALUES) * $(count_words $BI_VALUES) \
           * $(count_words $MG_VALUES) * $(count_words $MI_VALUES) ))

echo "sign-bias grid: ${n_blocks} blocks x ${n_cells} cells = $(( n_blocks * n_cells ))" \
     "| K=${K} | chunk=${CHUNK} | threads=${THREADS}"
echo "seed rule: ${MASTER_SEED} + 1000000*n + 10000*d + chunk   (bias-independent -- CRN)"

i=0
failed=0
t_start=$(date +%s)
for n in $N_VALUES; do
  for d in $D_VALUES; do
    i=$(( i + 1 ))
    # One seed for the whole block at this (n, d) -- the CRN policy.
    seed=$(( MASTER_SEED + 1000000 * n + 10000 * d + CHUNK ))
    elapsed=$(( $(date +%s) - t_start ))
    echo "== block [$i/$n_blocks] n=$n d=$d seed=$seed  (elapsed ${elapsed}s)"

    # No skip check here: the block driver names its own cells through
    # `_default_out` and skips the ones already on disk. Duplicating the
    # naming rule in shell is how the two would drift.
    cmd=(julia --project=. -t "$THREADS" scripts/sign_bias_block.jl
         "$n" "$d" "$K" "$seed" "$P" "$CHUNK"
         "bg=$BG_LIST" "bi=$BI_LIST" "mg=$MG_LIST" "mi=$MI_LIST")

    if [ "$DRY_RUN" = "1" ]; then
        printf '    %q ' "${cmd[@]}"; echo
    else
        # A failed block must not abort the sweep -- this runs unattended for
        # hours. The driver exits nonzero if ANY of its cells failed, having
        # already run the others. Log it, keep going, exit nonzero at the
        # end. Re-running the script retries only what is missing.
        if ! "${cmd[@]}"; then
            echo "!! FAILED (>=1 cell): n=$n d=$d"
            failed=$(( failed + 1 ))
        fi
    fi
  done
done

echo "done in $(( $(date +%s) - t_start ))s | failed blocks: ${failed}"
echo "next: julia --project=. scripts/merge_prob_feasibility.jl"
[ "$failed" -eq 0 ]
