#!/usr/bin/env bash
# scripts/sweep_moment_matched.sh
#
# Experiment B (R3.3): the four moment-matched cells at every (n, d),
# driven from `moment_matched_block.jl`.
#
#   C1  symmetric, E[a] = 0     baseline (== Experiment A's (0, 0) cell)
#   C2  skewed,    E[a] = sigma*m   (== Experiment A's (0, b) cell)
#   C3  symmetric, E[a] = sigma*m   mean without skew
#   C4  skewed,    E[a] = 0         skew without mean  <- decisive
#
# All four at E[a^2] = sigma^2, so the 2x2 (mean x shape) reading is not
# confounded by variance. The block driver rebuilds the knobs from
# `fold_moments(b)` and refuses to start if any cell has left the target.
#
# SAME SEED RULE AS EXPERIMENT A, deliberately: seed = f(n, d, chunk) only,
# with A's master seed. C1 and C2 are then bit-for-bit A's (bg = 0, bi = 0)
# and (bg = 0, bi = -1) cells -- same filename, already on disk -- so this
# sweep computes C3 and C4 and inherits the other two, with all four sharing
# the Gaussian stream. Overriding MASTER_SEED gives an independent replicate
# of the whole quartet instead; that is the knob to turn for one, not the
# grid or K.
#
# Every cell is unbiased or saturated, so none takes the partial-fold
# `rand` -- the quartet is paired trial by trial and the differences carry
# the low paired noise, which is what makes K = 300 enough to read a 2x2.
#
# Budget (laptop, 22 threads), from Experiment A's recorded per-cell times:
# the two new cells per block are ~2/9 of A's solver work plus one codegen
# per block, ~1 h over n, d <= 5, with (5, 5) alone about half of it.
#
# Usage:
#   scripts/sweep_moment_matched.sh                        # defaults below
#   DRY_RUN=1 scripts/sweep_moment_matched.sh              # print, don't run
#   N_VALUES="4 5" D_VALUES="4 5" scripts/sweep_moment_matched.sh
#   B=-0.5 scripts/sweep_moment_matched.sh                 # partial fold (unpaired)
#
# Then: julia --project=. scripts/merge_prob_feasibility.jl

set -euo pipefail

cd "$(dirname "$0")/.."

N_VALUES=${N_VALUES:-"1 2 3 4 5"}
D_VALUES=${D_VALUES:-"1 2 3 4 5"}
B=${B:--1.0}
K=${K:-300}
MASTER_SEED=${MASTER_SEED:-20260825}
CHUNK=${CHUNK:-0}
THREADS=${THREADS:-auto}
DRY_RUN=${DRY_RUN:-0}

# `p` is inert for `signed` (no Bernoulli mask) but still positional.
P=0.00

mkdir -p output/prob_feasibility

count_words() { echo $#; }

n_blocks=$(( $(count_words $N_VALUES) * $(count_words $D_VALUES) ))

echo "moment-matched grid: ${n_blocks} blocks x 4 cells = $(( n_blocks * 4 ))" \
     "| b=${B} | K=${K} | chunk=${CHUNK} | threads=${THREADS}"
echo "seed rule: ${MASTER_SEED} + 1000000*n + 10000*d + chunk   (CRN, shared with Experiment A)"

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
    cmd=(julia --project=. -t "$THREADS" scripts/moment_matched_block.jl
         "$n" "$d" "$K" "$seed" "$P" "$CHUNK" "b=$B")

    if [ "$DRY_RUN" = "1" ]; then
        printf '    %q ' "${cmd[@]}"; echo
    else
        # A failed block must not abort the sweep -- this runs unattended.
        # The driver exits nonzero if ANY of its cells failed, having
        # already run the others. Re-running retries only what is missing.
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
