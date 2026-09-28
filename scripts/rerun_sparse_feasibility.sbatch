#!/bin/bash
# scripts/rerun_sparse_feasibility.sbatch
#
# Round-1 revision re-run of the SPARSE ensemble only, after
# `sparse_variance`'s `min_masked_order` default moved 3 -> 2 (referee
# R2.3/sparsity: the sweep must mask every higher-order interaction, i.e.
# three-way and above, not only four-way and above).
#
# Why a dedicated script rather than an index range of
# sweep_prob_feasibility.sbatch: that array uses ONE CHUNKS_PER_CELL for
# the whole grid, but the original sparse sweep tapered the split by cost
# so every cell still lands on K = 1000:
#
#     d <= 4  ->  10 chunks x 100 trials
#     d  = 5  ->  20 chunks x  50 trials
#     d  = 6  ->  25 chunks x  40 trials
#
# giving 300 tasks per n, 1800 over n = 1..6.
#
# Reproducing the original chunk structure keeps the output filenames and
# the seed formula identical to the data being replaced, so every re-run
# chunk pairs with the chunk it supersedes. The worst chunk of the re-run
# (n=6, d=6, K_chunk=40) took 1.9 h on 16 cores.
#
# n = 7 IS EXCLUDED. Its 300 tasks were ~90% of the original sparse run's
# core-hours (worst chunk 20.8 h), so the re-run stops at n = 6 and the
# superseded n = 7 cells were removed from output/ rather than left at the
# old threshold. n is the outer loop of the task list: appending 7 to
# N_VALUES adds indices 1800-2099 and moves no other index.
#
# d = 1 IS DELIBERATELY EXCLUDED. A degree-1 system has no monomial with
# |l| >= 2, so the mask is a no-op under BOTH the old and new threshold and
# those chunk CSVs remain bit-for-bit valid. Re-running them would burn
# compute to reproduce identical numbers.
#
# Seeds use e_idx = 2 -- sparse's position in the ENSEMBLES array at the
# time the original sweep ran -- so the seed convention is unchanged.
#
# BEFORE SUBMITTING: archive the superseded chunk CSVs, or every task will
# hit the resume-skip and exit without doing anything:
#     mkdir -p output/prob_feasibility_sparse_mmo3
#     mv output/prob_feasibility/sparse_n*_d[23456]_*.csv \
#        output/prob_feasibility_sparse_mmo3/
#
# 1800 TASKS DO NOT FIT ONE ARRAY: the caslake QOS caps a user at 1000
# submitted jobs. As run (2026-09-28), from the repo root:
#     sbatch scripts/rerun_sparse_feasibility.sbatch   # 1200-1799, n >= 5
#     sbatch scripts/rerun_sparse_packed.sbatch        # 0-1199,    n <= 4
# The second packs the cheap cells 100 to a job and runs THIS script once
# per index, so seeds, K_chunk and filenames are those of a plain array.
#
# Then merge as usual:
#     julia --project=. scripts/merge_prob_feasibility.jl

#SBATCH --job-name=rzhoi-sparse-rerun
#SBATCH --account=pi-salesina
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1-12:00:00
#SBATCH --array=1200-1799
#SBATCH --output=output/slurm/sparse-rerun-%A_%a.out
#SBATCH --error=output/slurm/sparse-rerun-%A_%a.err

set -euo pipefail

N_VALUES=(1 2 3 4 5 6)          # n=7 excluded: see header
D_VALUES=(2 3 4 5 6)            # d=1 excluded: mask is a no-op there
P_VALUES=(0.10 0.30 0.50 0.80)

MASTER_SEED=${MASTER_SEED:-20260519}
E_IDX=${E_IDX:-2}               # sparse's historical slot in ENSEMBLES

# Per-degree (chunks, trials-per-chunk); product is K = 1000 for every d.
chunks_for_d() { case "$1" in 5) echo 20 ;; 6) echo 25 ;; *) echo 10 ;; esac; }
kchunk_for_d() { case "$1" in 5) echo 50 ;; 6) echo 40 ;; *) echo 100 ;; esac; }

# Flatten (n, d, p, chunk) into a task list; the array index selects one.
# Built the same way on every task so the mapping is stable.
tasks=()
for n in "${N_VALUES[@]}"; do
  for d in "${D_VALUES[@]}"; do
    nchunk=$(chunks_for_d "$d")
    for p in "${P_VALUES[@]}"; do
      for ((c = 0; c < nchunk; c++)); do
        tasks+=("$n $d $p $c")
      done
    done
  done
done

TOTAL=${#tasks[@]}
idx=${SLURM_ARRAY_TASK_ID}
if [ "$idx" -ge "$TOTAL" ]; then
    echo "task id $idx out of range [0, $TOTAL)" >&2
    exit 1
fi

read -r n d p chunk <<< "${tasks[$idx]}"

p_idx=0
for i in "${!P_VALUES[@]}"; do
    [[ "${P_VALUES[$i]}" == "$p" ]] && p_idx=$i && break
done

# Same seed formula as sweep_prob_feasibility.sbatch.
seed=$(( MASTER_SEED + 100000000 * E_IDX + 1000000 * n + 10000 * d + 1000 * p_idx + chunk ))

K_CHUNK=$(kchunk_for_d "$d")

module load julia/1.12.5

cd "$SLURM_SUBMIT_DIR"
mkdir -p output/prob_feasibility output/slurm

export JULIA_NUM_THREADS=${SLURM_CPUS_PER_TASK}

out="output/prob_feasibility/sparse_n${n}_d${d}_p${p}_chunk${chunk}.csv"

if [ -f "$out" ]; then
    echo "$(date) | task=${SLURM_ARRAY_TASK_ID} ${out} already present — skipping"
    echo "  (if this is the stale min_masked_order=3 data, archive it first — see header)"
    exit 0
fi

echo "$(date) | task=${SLURM_ARRAY_TASK_ID} ensemble=sparse n=${n} d=${d} p=${p} chunk=${chunk} K_chunk=${K_CHUNK} seed=${seed} threads=${SLURM_CPUS_PER_TASK}"

julia --project=. scripts/prob_feasibility_cell.jl sparse "$n" "$d" "$K_CHUNK" "$seed" "$p" "$out"
