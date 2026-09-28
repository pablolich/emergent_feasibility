#!/bin/bash
# scripts/sweep_orthant_stats.sbatch
#
# SLURM job-array wrapper for D5 (R3.2), the orthant-occupancy study: the
# cluster form of `scripts/sweep_orthant_stats.sh`. One array task = one
# (ensemble, n, d) cell = one `orthant_stats_cell.jl` process.
#
#     ensembles = (kss competitive)
#     n_values  = (1 2 3 4 5)
#     d_values  = (1 2 3 4 5)
#     K         = 1000
#     => 2 * 5 * 5 = 50 tasks
#
# SEED RULE -- READ BEFORE EDITING. The seed is a function of (n, d, chunk)
# ONLY, never of the ensemble. This is COMMON RANDOM NUMBERS and it is the
# OPPOSITE of `sweep_prob_feasibility.sbatch`, which offsets the seed by
# ensemble index to keep its cells independent. Do not copy that file's seed
# line here. Both arms are unbiased (b = 0) or saturated (b = +-1) in sign
# bias, so neither takes `_draw_params`' partial-fold branch and trial k of
# the two arms folds the SAME Gaussian vector; the two arms are read as a
# paired difference, and an ensemble-dependent seed would silently destroy
# the pairing while leaving every number plausible.
#
# NOT CHUNKED. The worst cell (n=5, d=5) measures 164 s fixed + 1.44 s/trial
# at 22 threads, i.e. ~26 min at K=1000; at 16 cpus and a slower core expect
# well under 2 h. That is comfortably inside the wall limit, so chunking
# would buy nothing but a merge that has to pool. CHUNK is still exposed for
# a top-up run: `CHUNK=1 sbatch ...` writes a disjoint set of cells with a
# different seed, and `merge_orthant_stats.jl` pools chunks by re-running the
# estimators over the concatenated trials.
#
# Index decoding: ensemble fastest, then d, then n -- so the two arms of one
# (n, d) sit at adjacent array indices and tend to run together.
#
# Submit from the repo root:
#     sbatch scripts/sweep_orthant_stats.sbatch
#     K=300 sbatch scripts/sweep_orthant_stats.sbatch          # cheaper pass
#     CHUNK=1 sbatch scripts/sweep_orthant_stats.sbatch        # top-up
#
# Re-running is safe: a task whose stats CSV exists is skipped. That file is
# written LAST of the five, so its existence implies the other four; a task
# killed mid-cell is retried rather than half-skipped.
#
# After all tasks finish:
#     julia --project=. scripts/merge_orthant_stats.jl
#
# Per-cell CSVs land in output/orthant_*/; SLURM logs in output/slurm/.

#SBATCH --job-name=rzhoi-orthants
#SBATCH --account=pi-salesina
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-49
#SBATCH --output=output/slurm/orthants-%A_%a.out
#SBATCH --error=output/slurm/orthants-%A_%a.err

set -euo pipefail

ENSEMBLES=(kss competitive)
N_VALUES=(1 2 3 4 5)
D_VALUES=(1 2 3 4 5)

K=${K:-1000}
CHUNK=${CHUNK:-0}
# Deliberately NOT Experiment A/B's master seed: nothing here pairs with those
# runs (different base schedule, different statistic, full enumeration instead
# of early stop), and an independent stream is what makes the plan's control --
# "Pf_emp agrees within SE with the KSS cells already in
# output/prob_feasibility/" -- a real check rather than a tautology.
MASTER_SEED=${MASTER_SEED:-20260902}

N_ENS=${#ENSEMBLES[@]}
N_N=${#N_VALUES[@]}
N_D=${#D_VALUES[@]}
TOTAL=$(( N_ENS * N_N * N_D ))

idx=${SLURM_ARRAY_TASK_ID}
if [ "$idx" -ge "$TOTAL" ]; then
    echo "task id $idx out of range [0, $TOTAL)" >&2
    exit 1
fi
e_idx=$(( idx % N_ENS )); idx=$(( idx / N_ENS ))
d_idx=$(( idx % N_D ));   idx=$(( idx / N_D ))
n_idx=$(( idx % N_N ))

ensemble=${ENSEMBLES[$e_idx]}
n=${N_VALUES[$n_idx]}
d=${D_VALUES[$d_idx]}

# CRN: no ensemble term. See the header.
seed=$(( MASTER_SEED + 1000000 * n + 10000 * d + CHUNK ))

module load julia/1.12.5

cd "$SLURM_SUBMIT_DIR"
mkdir -p output/orthant_stats output/slurm

# HC.jl per-solve threading is off in the fast path; `orthant_occupancy`
# parallelises the outer K loop across CPUS_PER_TASK, in batches floored at
# the thread count so the pool is never under-filled.
export JULIA_NUM_THREADS=${SLURM_CPUS_PER_TASK}

out="output/orthant_stats/${ensemble}_n${n}_d${d}_chunk${CHUNK}.csv"
if [ -f "$out" ]; then
    echo "$(date) | task=${SLURM_ARRAY_TASK_ID} ${out} exists — skipping"
    exit 0
fi

echo "$(date) | task=${SLURM_ARRAY_TASK_ID} ensemble=${ensemble} n=${n} d=${d} K=${K} seed=${seed} chunk=${CHUNK} threads=${SLURM_CPUS_PER_TASK}"

julia --project=. scripts/orthant_stats_cell.jl "$ensemble" "$n" "$d" "$K" "$seed" "$CHUNK" "$out"
