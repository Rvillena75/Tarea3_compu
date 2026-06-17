#!/bin/bash
#SBATCH --job-name=nmf_job
#SBATCH --partition=hpc-iic3533
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --ntasks-per-socket=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=results/cluster/slurm_%x_%j.out
#SBATCH --error=results/cluster/slurm_%x_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

PR="${PR:-1}"
PC="${PC:-1}"
M="${M:-20000}"
N="${N:-5000}"
K="${K:-20}"
MAX_ITER="${MAX_ITER:-30}"
TOL="${TOL:-1e-4}"
SEED="${SEED:-42}"
DTYPE="${DTYPE:-float64}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MPI_LAUNCHER="${MPI_LAUNCHER:-mpirun}"
EXPERIMENT_LABEL="${EXPERIMENT_LABEL:-pr${PR}_pc${PC}_T${SLURM_CPUS_PER_TASK}}"
EXPERIMENT_KIND="${EXPERIMENT_KIND:-main_sweep}"
NTASKS_PER_SOCKET="${NTASKS_PER_SOCKET:-unknown}"

mkdir -p results/cluster/json results/cluster/logs

if [ -x "$PWD/.venv/bin/python" ] && [ "${USE_CONDA:-0}" != "1" ]; then
  source "$PWD/.venv/bin/activate"
  PYTHON_BIN="$PWD/.venv/bin/python"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate iic3533
elif [ -f "$HOME/miniconda3/bin/activate" ]; then
  source "$HOME/miniconda3/bin/activate" iic3533
else
  echo "No encontre Miniconda en ~/miniconda3; usando Python del entorno actual." >&2
fi

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export BLIS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export EXPERIMENT_LABEL EXPERIMENT_KIND NTASKS_PER_SOCKET

JSON_OUT="results/cluster/json/${EXPERIMENT_LABEL}_${SLURM_JOB_ID}.json"

echo "job_id=$SLURM_JOB_ID label=$EXPERIMENT_LABEL kind=$EXPERIMENT_KIND"
echo "nodes=$SLURM_JOB_NUM_NODES ntasks=$SLURM_NTASKS cpus_per_task=$SLURM_CPUS_PER_TASK ntasks_per_socket=$NTASKS_PER_SOCKET"
echo "grid=${PR}x${PC} m=$M n=$N k=$K max_iter=$MAX_ITER tol=$TOL dtype=$DTYPE"
echo "nodelist=${SLURM_NODELIST:-unknown}"

if [ "$MPI_LAUNCHER" = "srun" ]; then
  srun -n "$SLURM_NTASKS" "$PYTHON_BIN" nmf_distributed.py \
    --pr "$PR" --pc "$PC" --m "$M" --n "$N" --k "$K" \
    --max-iter "$MAX_ITER" --tol "$TOL" --seed "$SEED" --dtype "$DTYPE" \
    --output-json "$JSON_OUT"
else
  mpirun -n "$SLURM_NTASKS" "$PYTHON_BIN" nmf_distributed.py \
    --pr "$PR" --pc "$PC" --m "$M" --n "$N" --k "$K" \
    --max-iter "$MAX_ITER" --tol "$TOL" --seed "$SEED" --dtype "$DTYPE" \
    --output-json "$JSON_OUT"
fi

echo "json=$JSON_OUT"
