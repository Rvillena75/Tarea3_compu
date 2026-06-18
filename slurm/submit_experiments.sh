#!/bin/bash
# Submit all Tarea 3 NMF experiments to Slurm.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="$SCRIPT_DIR/run_nmf_job.sbatch"

M="${M:-20000}"
N="${N:-5000}"
K="${K:-20}"
MAX_ITER="${MAX_ITER:-30}"
TOL="${TOL:-1e-4}"
SEED="${SEED:-42}"
DTYPE="${DTYPE:-float64}"
MPI_LAUNCHER="${MPI_LAUNCHER:-mpirun}"
PARTITION="${PARTITION:-hpc-iic3533}"
MULTI_NODE_PARTITION="${MULTI_NODE_PARTITION:-ialab}"
SKIP_ONE_NODE_SWEEP="${SKIP_ONE_NODE_SWEEP:-0}"
NODELIST_OPT=()

if [ -n "${NODELIST:-}" ]; then
  NODELIST_OPT=(--nodelist="$NODELIST")
fi

submit_case() {
  local cfg="$1"
  local pr="$2"
  local pc="$3"
  local t="$4"
  local nodes="$5"
  local ntasks_per_node="$6"
  local ntasks_per_socket="$7"
  local kind="${8:-main_sweep}"
  local partition="$PARTITION"

  if [ "$nodes" -gt 1 ]; then
    partition="$MULTI_NODE_PARTITION"
  fi

  local ntasks=$((pr * pc))
  local label="c${cfg}_${pr}x${pc}_T${t}"

  sbatch \
    --job-name="nmf_${label}" \
    --partition="$partition" \
    --nodes="$nodes" \
    --ntasks="$ntasks" \
    --ntasks-per-node="$ntasks_per_node" \
    --ntasks-per-socket="$ntasks_per_socket" \
    --cpus-per-task="$t" \
    --export=ALL,PR="$pr",PC="$pc",M="$M",N="$N",K="$K",MAX_ITER="$MAX_ITER",TOL="$TOL",SEED="$SEED",DTYPE="$DTYPE",MPI_LAUNCHER="$MPI_LAUNCHER",EXPERIMENT_LABEL="$label",EXPERIMENT_KIND="$kind",NTASKS_PER_SOCKET="$ntasks_per_socket" \
    "${NODELIST_OPT[@]}" \
    "$JOB_SCRIPT"
}

# Main table from the statement. This block can be skipped when resuming after
# the first 15 submissions from an interrupted run.
if [ "$SKIP_ONE_NODE_SWEEP" != "1" ]; then
  for t in 1 2 4; do
    submit_case 0 1 1 "$t" 1 1 1
    submit_case 1 2 1 "$t" 1 2 1
    submit_case 2 1 2 "$t" 1 2 1
  done

  for t in 1 2; do
    submit_case 3 2 2 "$t" 1 4 2
    submit_case 4 4 1 "$t" 1 4 2
    submit_case 5 1 4 "$t" 1 4 2
  done
fi

submit_case 3 2 2 4 2 2 1
submit_case 4 4 1 4 2 2 1
submit_case 5 1 4 4 2 2 1

# Additional NUMA affinity comparison requested by the statement.
# Same mathematical problem: two MPI processes on one node with T=2.
submit_case numa_one_socket_per_rank 2 1 2 1 2 1 numa
submit_case numa_same_socket 2 1 2 1 2 2 numa
