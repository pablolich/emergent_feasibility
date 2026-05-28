#!/bin/bash
# scripts/sweep_prob_feasibility.sbatch
#
# SLURM job-array wrapper for the feasibility sweep across all ensembles,
# with each (ensemble, n, d, p) cell SPLIT into CHUNKS_PER_CELL independent
# chunks so the array can grow large.
# Each array task estimates P(N_R+ ≥ 1) on K_CHUNK trials of one
# (ensemble, n, d, p, chunk) tuple via `prob_feasibility_cell.jl`. The
# merge step aggregates chunks back to per-cell K_TOTAL = K_CHUNK × CHUNKS_PER_CELL.
#
# Layout (default — see TOTAL below for the exact array size):
#     ensembles        = (kss taylor truncated sparse uniform taylor05)
#     n_values         = (1 2 3 4 5 6 7)
#     d_values         = (1 2 3 4 5 6)
#     p_values         = (0.10 0.30 0.50 0.80)
#     chunks_per_cell  = 10
#     K per chunk      = 100   (so K_total per cell = 1000)
#
# Index decoding (chunk fastest, then p, then d, then n, then ensemble),
# so the 10 chunks of one cell occupy contiguous array indices.
#
# Dense ensembles (kss, taylor, truncated, uniform, taylor05) don't read p
# — to avoid wasted compute, tasks with ensemble != sparse AND p_idx > 0
# early-exit. Sparse uses every p in P_VALUES.
#
# Submit from the repo root:
#     sbatch scripts/sweep_prob_feasibility.sbatch                # full grid
#     K=2000 CHUNKS_PER_CELL=20 sbatch ...                        # finer split
#
# Re-running is safe: tasks whose chunk CSV exists OR whose cell legacy
# (un-chunked) CSV exists are skipped. To force a re-run, delete the
# relevant per-chunk / legacy CSV first.
#
# After all tasks finish, merge with:
#     julia --project=. scripts/merge_prob_feasibility.jl
#
# Per-chunk CSVs land in output/prob_feasibility/; SLURM logs in output/slurm/.

#SBATCH --job-name=rzhoi-feasibility
#SBATCH --account=pi-salesina
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1-12:00:00
#SBATCH --array=0-10079
#SBATCH --output=output/slurm/feasibility-%A_%a.out
#SBATCH --error=output/slurm/feasibility-%A_%a.err

set -euo pipefail

ENSEMBLES=(kss taylor truncated sparse uniform taylor05)
N_VALUES=(1 2 3 4 5 6 7)
D_VALUES=(1 2 3 4 5 6)
P_VALUES=(0.10 0.30 0.50 0.80)

# Tunables (override on the sbatch command line).
K=${K:-1000}                              # total trials per (ensemble, n, d, p)
CHUNKS_PER_CELL=${CHUNKS_PER_CELL:-10}
MASTER_SEED=${MASTER_SEED:-20260519}

N_ENS=${#ENSEMBLES[@]}
N_N=${#N_VALUES[@]}
N_D=${#D_VALUES[@]}
N_P=${#P_VALUES[@]}
TOTAL=$(( N_ENS * N_N * N_D * N_P * CHUNKS_PER_CELL ))   # 10080 by default
# Of these, dense ensembles (kss, taylor, truncated, uniform, taylor05) at
# p_idx > 0 early-exit, so the effective compute is
# 10080 − 5*7*6*(N_P-1)*CHUNKS_PER_CELL = 3780 cells.

if (( K % CHUNKS_PER_CELL != 0 )); then
    echo "K=$K not divisible by CHUNKS_PER_CELL=$CHUNKS_PER_CELL" >&2
    exit 1
fi
K_CHUNK=$(( K / CHUNKS_PER_CELL ))

# Decode SLURM_ARRAY_TASK_ID → (e_idx, n_idx, d_idx, p_idx, c_idx). Chunk
# varies fastest, then p, then d, then n, then ensemble — so all chunks of
# one cell are contiguous in array-index space.
idx=${SLURM_ARRAY_TASK_ID}
if [ "$idx" -ge "$TOTAL" ]; then
    echo "task id $idx out of range [0, $TOTAL)" >&2
    exit 1
fi
c_idx=$(( idx % CHUNKS_PER_CELL )); idx=$(( idx / CHUNKS_PER_CELL ))
p_idx=$(( idx % N_P ));             idx=$(( idx / N_P ))
d_idx=$(( idx % N_D ));             idx=$(( idx / N_D ))
n_idx=$(( idx % N_N ));             idx=$(( idx / N_N ))
e_idx=$(( idx % N_ENS ))

ensemble=${ENSEMBLES[$e_idx]}
n=${N_VALUES[$n_idx]}
d=${D_VALUES[$d_idx]}
p=${P_VALUES[$p_idx]}
chunk=${c_idx}

# Dense ensembles ignore p — run them only at p_idx=0 to avoid duplicating
# identical work for each P_VALUES entry. The p tag on dense output rows
# is still emitted (as P_VALUES[0]) so downstream merge has a uniform schema.
if [[ "$ensemble" != "sparse" && "$p_idx" -gt 0 ]]; then
    echo "$(date) | task=${SLURM_ARRAY_TASK_ID} skip ${ensemble} at p_idx=${p_idx} (dense ensembles run only at p_idx=0)"
    exit 0
fi

# Independent seed per (ensemble, n, d, p, chunk). Offsets keep the streams
# disjoint without collisions for n ≤ 99, d ≤ 99, p_idx ≤ 99, chunk ≤ 999.
seed=$(( MASTER_SEED + 100000000 * e_idx + 1000000 * n + 10000 * d + 1000 * p_idx + chunk ))

module load julia/1.12.5

cd "$SLURM_SUBMIT_DIR"
mkdir -p output/prob_feasibility output/slurm

# HC.jl per-solve threading is off in the fast path; Threads.@threads
# parallelises the outer K loop across CPUS_PER_TASK.
export JULIA_NUM_THREADS=${SLURM_CPUS_PER_TASK}

out="output/prob_feasibility/${ensemble}_n${n}_d${d}_p${p}_chunk${chunk}.csv"
legacy_chunk="output/prob_feasibility/${ensemble}_n${n}_d${d}_chunk${chunk}.csv"
legacy_cell="output/prob_feasibility/${ensemble}_n${n}_d${d}.csv"

if [ -f "$out" ] || [ -f "$legacy_chunk" ] || [ -f "$legacy_cell" ]; then
    echo "$(date) | task=${SLURM_ARRAY_TASK_ID} ${out} already covered — skipping"
    exit 0
fi

echo "$(date) | task=${SLURM_ARRAY_TASK_ID} ensemble=${ensemble} n=${n} d=${d} p=${p} chunk=${chunk} K_chunk=${K_CHUNK} seed=${seed} threads=${SLURM_CPUS_PER_TASK}"

julia --project=. scripts/prob_feasibility_cell.jl "$ensemble" "$n" "$d" "$K_CHUNK" "$seed" "$p" "$out"
