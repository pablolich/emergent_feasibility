#!/bin/bash
# scripts/topup_kss_n7_d6.sbatch
#
# Top-up of the one incomplete cell of the feasibility sweep: kss at
# (n, d) = (7, 6) finished 6 of its 10 chunks (1, 2, 4, 5, 6, 8) and so sits
# at K = 600 while every other cell of the published grid has K = 1000. This
# runs the four missing chunks (0, 3, 7, 9) with the SEEDS AND FILENAMES the
# original sweep would have given them:
#
#     seed = 20260519 + 100000*n + 1000*d + chunk = 20966519 + chunk
#     out  = output/prob_feasibility/kss_n7_d6_chunk<c>.csv
#
# — the pre-p-axis convention of the run that produced the other six, read
# back off their `seed` column (chunk c carries 20966519 + c). Reproducing it
# rather than taking sweep_prob_feasibility.sbatch's current formula is what
# keeps the ten chunks ONE cell: the seeds stay disjoint from the six already
# on disk, and the filename stays in the same series.
#
# 48 CPUs, not the sweep's 16. The six finished chunks took 27.6-35.5 h wall
# each against the sweep's 36 h limit, which is the likely reason four are
# missing. Per-trial serial cost is ~5.2 h, so 100 trials over 48 threads is
# ~3 trials deep -> ~16 h wall; the 36 h limit is kept as headroom.
#
# Schema note: the merge groups on (ensemble, n, d, p, ...) and the six
# legacy chunks predate the `p` column, so they group at p = missing. The
# cell script emits `p`, which would split the cell into two merged rows
# (K = 600 at p missing, K = 400 at p = 0.10). The post-step below drops the
# column back to the legacy header; the untouched original is kept beside it
# as <name>.csv.full, which the merge's *.csv glob ignores.
#
# Submit from the repo root:
#     sbatch scripts/topup_kss_n7_d6.sbatch
#
# Then pull output/prob_feasibility/kss_n7_d6_chunk*.csv back and re-merge:
#     julia --project=. scripts/merge_prob_feasibility.jl

#SBATCH --job-name=rzhoi-topup-n7d6
#SBATCH --account=pi-salesina
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=150G
#SBATCH --time=1-12:00:00
#SBATCH --array=0-3
#SBATCH --output=output/slurm/topup-n7d6-%A_%a.out
#SBATCH --error=output/slurm/topup-n7d6-%A_%a.err

set -euo pipefail

CHUNKS=(0 3 7 9)
MASTER_SEED=20260519
n=7
d=6
K_CHUNK=100
p=0.10

chunk=${CHUNKS[$SLURM_ARRAY_TASK_ID]}
seed=$(( MASTER_SEED + 100000 * n + 1000 * d + chunk ))

module load julia/1.12.5

cd "$SLURM_SUBMIT_DIR"
mkdir -p output/prob_feasibility output/slurm

export JULIA_NUM_THREADS=${SLURM_CPUS_PER_TASK}

out="output/prob_feasibility/kss_n7_d6_chunk${chunk}.csv"
if [ -f "$out" ]; then
    echo "$(date) | task=${SLURM_ARRAY_TASK_ID} ${out} already present — skipping"
    exit 0
fi

echo "$(date) | task=${SLURM_ARRAY_TASK_ID} ensemble=kss n=${n} d=${d} chunk=${chunk} K_chunk=${K_CHUNK} seed=${seed} threads=${SLURM_CPUS_PER_TASK}"

julia --project=. scripts/prob_feasibility_cell.jl kss "$n" "$d" "$K_CHUNK" "$seed" "$p" "$out"

# Drop the `p` column so the chunk merges with the six legacy ones.
# Header-driven, so a column reorder upstream cannot silently mis-shuffle it.
KEEP="ensemble,n,d,K,seed,probability,se,n_feasible,threads,seconds"
if awk -F, -v OFS=, -v keep="$KEEP" '
      BEGIN { nk = split(keep, k, ",") }
      NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i
                for (j = 1; j <= nk; j++)
                    if (!(k[j] in col)) { print "missing column " k[j] > "/dev/stderr"; exit 1 } }
      { for (j = 1; j <= nk; j++)
            printf "%s%s", (NR == 1 ? k[j] : $col[k[j]]), (j < nk ? OFS : ORS) }
   ' "$out" > "${out}.legacy"; then
    cp "$out" "${out}.full"
    mv "${out}.legacy" "$out"
    echo "$(date) | normalised ${out} to the legacy schema (original kept as ${out}.full)"
else
    rm -f "${out}.legacy"
    echo "$(date) | WARNING: could not normalise ${out}; left in the p-column schema" >&2
fi

echo "$(date) | task=${SLURM_ARRAY_TASK_ID} done"
