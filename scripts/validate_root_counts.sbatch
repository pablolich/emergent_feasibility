#!/bin/bash
# scripts/validate_root_counts.sbatch
#
# Single-job SLURM wrapper around scripts/validate_root_counts.jl for Midway3.
#
# Submit from the repo root:
#     sbatch scripts/validate_root_counts.sbatch                 # defaults
#     sbatch scripts/validate_root_counts.sbatch 1:6 2:4 200     # custom sweep
#
# Args are forwarded verbatim to the Julia script: <N_RANGE> <D_RANGE> [K].
# CSV lands in output/validate_root_counts.csv; SLURM logs in output/slurm-*.{out,err}.

#SBATCH --job-name=rzhoi-validate
#SBATCH --account=pi-CHANGEME           # set to your RCC allocation
#SBATCH --partition=caslake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=output/slurm-%j.out
#SBATCH --error=output/slurm-%j.err

set -euo pipefail

module load julia/1.12.5

cd "$SLURM_SUBMIT_DIR"
mkdir -p output

# HC.jl auto-parallelizes path tracking across available threads.
export JULIA_NUM_THREADS=${SLURM_CPUS_PER_TASK}

julia --project=. scripts/validate_root_counts.jl "$@"
