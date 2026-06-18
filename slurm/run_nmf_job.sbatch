#!/bin/bash
#SBATCH --job-name=nmf_job
#SBATCH --partition=hpc-iic3533
# yodaxico no expone libmpi.so en los nodos de computo.
#SBATCH --exclude=yodaxico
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
PROJECT_DIR="$(pwd -P)"

PR="${PR:-1}"
PC="${PC:-1}"
M="${M:-20000}"
N="${N:-5000}"
K="${K:-20}"
MAX_ITER="${MAX_ITER:-30}"
TOL="${TOL:-1e-4}"
SEED="${SEED:-42}"
DTYPE="${DTYPE:-float64}"
PYTHON_BIN="${PYTHON_BIN:-}"
MPI_LAUNCHER="${MPI_LAUNCHER:-mpirun}"
EXPERIMENT_LABEL="${EXPERIMENT_LABEL:-pr${PR}_pc${PC}_T${SLURM_CPUS_PER_TASK}}"
EXPERIMENT_KIND="${EXPERIMENT_KIND:-main_sweep}"
NTASKS_PER_SOCKET="${NTASKS_PER_SOCKET:-unknown}"

mkdir -p results/cluster/json results/cluster/logs

if [ -d "$PROJECT_DIR/.venv" ] && [ "${USE_CONDA:-0}" != "1" ]; then
  if [ ! -x "$PROJECT_DIR/.venv/bin/python" ]; then
    echo "El virtualenv existe, pero .venv/bin/python no es ejecutable en este nodo." >&2
    echo "Recrealo con: rm -rf .venv && python3 -m venv .venv" >&2
    exit 1
  fi
  PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate iic3533
  PYTHON_BIN="$(command -v python)"
elif [ -f "$HOME/miniconda3/bin/activate" ]; then
  source "$HOME/miniconda3/bin/activate" iic3533
  PYTHON_BIN="$(command -v python)"
else
  echo "No encontre Miniconda en ~/miniconda3; usando Python del entorno actual." >&2
fi

if [ -z "${PYTHON_BIN:-}" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

if ! "$PYTHON_BIN" -c 'import numpy, mpi4py' >/dev/null 2>&1; then
  echo "El Python seleccionado ($PYTHON_BIN) no puede importar numpy y mpi4py." >&2
  echo "Instala las dependencias con: .venv/bin/python -m pip install -r requirements.txt" >&2
  exit 1
fi

if [ "$PYTHON_BIN" = "python" ]; then
  PYTHON_BIN="/usr/bin/python"
fi

if [ "$PYTHON_BIN" = "python3" ]; then
  PYTHON_BIN="/usr/bin/python3"
fi

if [ -z "${PYTHON_BIN:-}" ]; then
  echo "No encontre un ejecutable de Python valido en PATH." >&2
  exit 1
fi

MPI_LAUNCHER_BIN="$(command -v "$MPI_LAUNCHER" || true)"
if [ -z "$MPI_LAUNCHER_BIN" ]; then
  echo "No encontre el launcher MPI '$MPI_LAUNCHER' en PATH." >&2
  exit 1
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
  "$MPI_LAUNCHER_BIN" -n "$SLURM_NTASKS" "$PYTHON_BIN" nmf_distributed.py \
    --pr "$PR" --pc "$PC" --m "$M" --n "$N" --k "$K" \
    --max-iter "$MAX_ITER" --tol "$TOL" --seed "$SEED" --dtype "$DTYPE" \
    --output-json "$JSON_OUT"
else
  "$MPI_LAUNCHER_BIN" -n "$SLURM_NTASKS" "$PYTHON_BIN" nmf_distributed.py \
    --pr "$PR" --pc "$PC" --m "$M" --n "$N" --k "$K" \
    --max-iter "$MAX_ITER" --tol "$TOL" --seed "$SEED" --dtype "$DTYPE" \
    --output-json "$JSON_OUT"
fi

echo "json=$JSON_OUT"
