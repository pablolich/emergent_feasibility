#!/usr/bin/env bash
# scripts/sweep_orthant_stats.sh
#
# D5 (R3.2): the orthant-occupancy study. Two ensembles differing ONLY in sign
# structure -- second moments identical -- over n, d <= 5:
#
#   kss          multinomial_variance
#   competitive  signed_variance(bg = 1.0, bi = -1.0, base = multinomial_variance)
#
# The competitive arm is not decoration. It is the only direct measurement of
# assumption A (uniformity) FAILING, and it answers the half of R3.2 asking
# after "the consequences of sign symmetry for counting the expected number of
# positive roots" -- linking R3.2 to R3.3 rather than answering them apart.
#
# COMMON RANDOM NUMBERS, as in Experiments A and B: the seed is a function of
# (n, d, chunk) ONLY, never of the ensemble. Both arms are unbiased (b = 0) or
# saturated (b = +-1) in sign bias, so neither takes `_draw_params`' partial-fold
# branch, and trial k of the two arms folds the SAME Gaussian vector. The arms
# are read as a paired difference. (This is the opposite of
# `sweep_prob_feasibility.sbatch`, which offsets the seed by ensemble index to
# keep cells independent.)
#
# The master seed is NOT Experiment A/B's. Nothing here pairs with those runs
# -- different base schedule, different statistic, full enumeration instead of
# early stop -- and an independent stream keeps the control in the plan honest:
# `Pf_emp` measured here must agree WITHIN SE with the KSS cells already in
# output/prob_feasibility/, which is only a check if the two are not the same
# draws.
#
# ONE PROCESS PER CELL. Unlike the sign-bias grid there is no knob product at
# fixed (n, d) -- just two ensembles -- so a block driver would save one
# HomotopyContinuation codegen per (n, d) and buy nothing else. Loop order is
# (n, d) outer, ensemble inner, so an interrupted run leaves whole (n, d) pairs
# finished rather than a half-populated grid, and the paired arms of a cell are
# always both present or both absent.
#
# COST. Removing `stop_early_cb` is the whole cost story: under early stop the
# tracked fraction is about 1/(E[N+] + 1), and E[N+] = (sqrt(d)/2)^n ~ 1.8 at
# n = d = 5, so full enumeration runs ~3-5x per trial in the d > 4 corner and
# ~1x where P_f is small.
#
# MEASURED, not estimated (laptop, 22 threads, 2026-09-01): the worst cell
# n=5 d=5 costs 164 s fixed (julia start + HC codegen + start-system solve)
# plus 1.44 s per trial, so K=1000 is ~26 min for that cell and ~52 min for
# both arms. Every other cell is cheaper -- cost scales like d^n * C(n+d, d) --
# so the full n,d <= 5 grid is dominated by that corner. Re-measure on any
# other machine before committing:
#
#   CALIBRATE=1 scripts/sweep_orthant_stats.sh
#
# times the worst cell at K = 1 (start system + one trial, both arms) and
# projects the whole sweep. Do that before a long run; do not guess.
#
# Usage:
#   scripts/sweep_orthant_stats.sh                      # defaults below
#   DRY_RUN=1 scripts/sweep_orthant_stats.sh            # print, don't run
#   CALIBRATE=1 scripts/sweep_orthant_stats.sh          # time the worst cell
#   K=300 scripts/sweep_orthant_stats.sh                # cheaper pass
#   N_VALUES="5" D_VALUES="5" CHUNK=1 scripts/sweep_orthant_stats.sh   # top-up chunk
#
# Then: julia --project=. scripts/merge_orthant_stats.jl

set -euo pipefail

cd "$(dirname "$0")/.."

N_VALUES=${N_VALUES:-"1 2 3 4 5"}
D_VALUES=${D_VALUES:-"1 2 3 4 5"}
ENSEMBLES=${ENSEMBLES:-"kss competitive"}
K=${K:-1000}
MASTER_SEED=${MASTER_SEED:-20260902}
CHUNK=${CHUNK:-0}
THREADS=${THREADS:-auto}
DRY_RUN=${DRY_RUN:-0}
CALIBRATE=${CALIBRATE:-0}

mkdir -p output/orthant_stats

count_words() { echo $#; }
seed_for()    { echo $(( MASTER_SEED + 1000000 * $1 + 10000 * $2 + CHUNK )); }

# Milliseconds from ONE `date` call. Not `date +%s%3N`: coreutils here ignores
# the %3N width and emits full nanoseconds, so the digit count varies between
# calls and the difference of two such strings is nonsense. `10#` forces
# decimal on the zero-padded nanosecond field, which would otherwise read as
# octal.
now_ms() { local t; t=$(date +%s.%N); echo $(( ${t%.*} * 1000 + 10#${t#*.} / 1000000 )); }

# Calibration (sizing rule: never guess wall-times). Times the WORST
# cell twice -- K=1 and K=1+CAL_EXTRA -- so the fixed cost (julia start, HC
# codegen, start-system solve) and the marginal per-trial cost separate, then
# projects that cell at the requested K. The worst cell is the straggler that
# sets the run's wall time; every other cell costs strictly less. Output goes
# to a scratch path so it never lands where the resume logic would mistake it
# for a finished cell.
if [ "$CALIBRATE" = "1" ]; then
    n_max=$(for n in $N_VALUES; do echo "$n"; done | sort -n | tail -1)
    d_max=$(for d in $D_VALUES; do echo "$d"; done | sort -n | tail -1)
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    seed=$(seed_for "$n_max" "$d_max")
    # CAL_EXTRA must EXCEED the thread count or the projection is meaningless:
    # `orthant_occupancy` runs a batch of trials in parallel, so measuring
    # fewer trials than there are threads times one parallel batch and reports
    # the SERIAL per-trial cost -- an over-estimate by a factor of nthreads.
    # Two full batches is the smallest honest measurement.
    n_threads=$(julia --project=. -t "$THREADS" -e 'print(Threads.nthreads())')
    CAL_EXTRA=${CAL_EXTRA:-$(( 2 * n_threads ))}
    k_hi=$(( 1 + CAL_EXTRA ))
    echo "calibrating worst cell n=$n_max d=$d_max (K=1 vs K=$k_hi, threads=$n_threads)"
    for ens in $ENSEMBLES; do
        # Milliseconds, not seconds: at a cheap cell CAL_EXTRA trials cost well
        # under a second, and a whole-second clock turns startup jitter into a
        # negative marginal.
        for k in 1 "$k_hi"; do
            t0=$(now_ms)
            julia --project=. -t "$THREADS" scripts/orthant_stats_cell.jl \
                "$ens" "$n_max" "$d_max" "$k" "$seed" 0 \
                "$scratch/orthant_stats/cal.csv" >/dev/null 2>&1
            eval "ms_$k=$(( $(now_ms) - t0 ))"
        done
        eval "ms_hi=\$ms_$k_hi"
        delta=$(( ms_hi - ms_1 ))
        if [ "$delta" -le 0 ]; then
            echo "  $ens: fixed $(( ms_1 / 1000 ))s;" \
                 "$CAL_EXTRA trials are below the jitter floor -- this cell is free."
            echo "      -> K=$K at this cell: startup-dominated, ~$(( ms_1 / 1000 ))s"
        else
            per_trial_ms=$(( delta / CAL_EXTRA ))
            echo "  $ens: fixed $(( ms_1 / 1000 ))s (start + codegen + start system + 1 trial)," \
                 "marginal ${per_trial_ms}ms per trial at ${n_threads} threads"
            secs=$(( (ms_1 + per_trial_ms * K) / 1000 ))
            echo "      -> K=$K at this cell: ~${secs}s (~$(( secs / 60 ))min)"
        fi
    done
    echo "cheaper cells cost strictly less; chunk this cell (CHUNK=1, 2, ...) if"
    echo "its projection is long, and taper K rather than letting it dominate."
    exit 0
fi

n_blocks=$(( $(count_words $N_VALUES) * $(count_words $D_VALUES) ))
n_ens=$(count_words $ENSEMBLES)

echo "orthant sweep: ${n_blocks} (n,d) x ${n_ens} ensembles = $(( n_blocks * n_ens )) cells" \
     "| K=${K} | chunk=${CHUNK} | threads=${THREADS}"
echo "seed rule: ${MASTER_SEED} + 1000000*n + 10000*d + chunk   (ensemble-independent -- CRN)"

i=0
failed=0
t_start=$(date +%s)
for n in $N_VALUES; do
  for d in $D_VALUES; do
    seed=$(seed_for "$n" "$d")
    for ens in $ENSEMBLES; do
      i=$(( i + 1 ))
      out="output/orthant_stats/${ens}_n${n}_d${d}_chunk${CHUNK}.csv"
      elapsed=$(( $(date +%s) - t_start ))
      if [ -f "$out" ]; then
          echo "== [$i/$(( n_blocks * n_ens ))] $out exists -- skipping"
          continue
      fi
      echo "== [$i/$(( n_blocks * n_ens ))] $ens n=$n d=$d seed=$seed  (elapsed ${elapsed}s)"

      cmd=(julia --project=. -t "$THREADS" scripts/orthant_stats_cell.jl
           "$ens" "$n" "$d" "$K" "$seed" "$CHUNK")

      if [ "$DRY_RUN" = "1" ]; then
          printf '    %q ' "${cmd[@]}"; echo
      else
          # A failed cell must not abort the sweep -- this runs unattended for
          # hours. Log it, keep going, exit nonzero at the end; re-running
          # retries only what is missing (the stats CSV is written last, so a
          # cell killed mid-write is retried rather than half-skipped).
          if ! "${cmd[@]}"; then
              echo "!! FAILED: $ens n=$n d=$d"
              failed=$(( failed + 1 ))
          fi
      fi
    done
  done
done

echo "done in $(( $(date +%s) - t_start ))s | failed cells: ${failed}"
echo "next: julia --project=. scripts/merge_orthant_stats.jl"
[ "$failed" -eq 0 ]
