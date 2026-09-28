#!/bin/bash
# scripts/rerun_sparse_packed.sbatch
#
# Runs PACK consecutive task indices of rerun_sparse_feasibility.sbatch
# serially in one job. Exists only because the caslake QOS caps a user at
# 1000 submitted jobs and the sparse re-run has 1800 tasks: the cheap cells
# (n <= 4, indices 0-1199, seconds of compute each) are packed 100 to a job
# so the whole re-run fits in one submission.
#
# Each index runs the UNMODIFIED task script with SLURM_ARRAY_TASK_ID set, so
# seed, K_chunk and output filename are exactly those of the plain array, and
# its resume-skip still applies.
#
# Submit from the repo root, alongside the plain array for n >= 5:
#     sbatch scripts/rerun_sparse_packed.sbatch          # 0-1199
#     sbatch scripts/rerun_sparse_feasibility.sbatch     # 1200-1799
#
# The task script runs in a subshell as a plain statement, NOT on the left of
# `||`: bash ignores `set -e` inside anything it runs in a tested context, and
# the task script relies on it.

#SBATCH --job-name=rzhoi-sparse-pack
#SBATCH --account=pi-salesina
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=0-12:00:00
#SBATCH --array=0-11
#SBATCH --output=output/slurm/sparse-pack-%A_%a.out
#SBATCH --error=output/slurm/sparse-pack-%A_%a.err

PACK=${PACK:-100}

cd "$SLURM_SUBMIT_DIR"

lo=$(( SLURM_ARRAY_TASK_ID * PACK ))
hi=$(( lo + PACK - 1 ))
t0=$(date +%s)
fail=0
for (( i = lo; i <= hi; i++ )); do
    ( export SLURM_ARRAY_TASK_ID=$i; source scripts/rerun_sparse_feasibility.sbatch )
    rc=$?
    [ "$rc" -eq 0 ] || { echo "index $i exited $rc" >&2; fail=1; }
    echo "$(date) | pack ${lo}-${hi}: $(( i - lo + 1 ))/${PACK} done, $(( $(date +%s) - t0 )) s elapsed"
done
exit $fail
