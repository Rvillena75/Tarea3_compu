# Uso del cluster para Tarea 3

Esta guia deja listo el flujo para ejecutar NMF distribuido con MPI + NumPy en
el cluster del curso y procesar los resultados para el informe.

## Acceso

Host:

```bash
kraken.ing.puc.cl
```

Usuario del grupo:

```bash
grupo40-iic3533
```

Conexion:

```bash
ssh grupo40-iic3533@kraken.ing.puc.cl
```

No guardar contrasenas en el repositorio. Si es el primer ingreso, cambiar la
contrasena inicial con:

```bash
passwd
```

## Subir la tarea

Desde la maquina local, en la carpeta `Tarea3`:

```bash
rsync -av --delete \
  --exclude 'results/' \
  --exclude '__pycache__/' \
  --exclude '.venv/' \
  ./ grupo40-iic3533@kraken.ing.puc.cl:~/Tarea3/
```

## Preparar entorno

En el cluster:

```bash
cd ~/Tarea3

if [ ! -d ~/miniconda3 ]; then
  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda create -n iic3533 -y python=3.11
conda activate iic3533
conda install -c conda-forge numpy mpi4py matplotlib -y

python -c "import numpy, mpi4py, matplotlib; print('OK')"
```

Si no se quiere usar Conda o el cluster no lo tiene instalado, usar un venv
local dentro de la tarea:

```bash
cd ~/Tarea3
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip wheel setuptools
.venv/bin/python -m pip install numpy mpi4py matplotlib
.venv/bin/python -c "import numpy, mpi4py, matplotlib; print('OK')"
```

`slurm/run_nmf_job.sbatch` usa automaticamente `./.venv/bin/python` si existe.
En Kraken se debe usar `mpirun`: el Open MPI de los nodos no tiene soporte PMI
para iniciar procesos MPI mediante `srun`. El script tambien excluye `yodaxico`,
porque ese nodo no expone `libmpi.so`.

## Prueba corta

Enviar una corrida pequena antes del barrido completo:

```bash
cd ~/Tarea3
sbatch \
  --job-name=nmf_smoke \
  --nodes=1 \
  --ntasks=4 \
  --ntasks-per-node=4 \
  --ntasks-per-socket=2 \
  --cpus-per-task=1 \
  --export=ALL,PR=2,PC=2,M=800,N=300,K=10,MAX_ITER=5,TOL=1e-4,EXPERIMENT_LABEL=smoke_2x2_T1,EXPERIMENT_KIND=smoke,NTASKS_PER_SOCKET=2 \
  slurm/run_nmf_job.sbatch
```

Revisar:

```bash
squeue -u grupo40-iic3533
tail -f results/cluster/slurm_nmf_smoke_<JOBID>.out
tail -f results/cluster/slurm_nmf_smoke_<JOBID>.err
```

## Barrido principal

El script `slurm/submit_experiments.sh` envia:

- las 18 configuraciones del enunciado: grillas `1x1`, `2x1`, `1x2`,
  `2x2`, `4x1`, `1x4` con `T=1,2,4`;
- las dos variantes NUMA con `pr*pc=2`, `T=2` y `--ntasks-per-socket=1`
  versus `--ntasks-per-socket=2`.

Ejecutar:

```bash
cd ~/Tarea3
bash slurm/submit_experiments.sh
```

Los casos de dos nodos se envian a `ialab`, porque al excluir `yodaxico` la
particion `hpc-iic3533` solo conserva un nodo utilizable. Si un envio anterior
se detuvo despues de los primeros 15 casos, reanudar sin duplicarlos con:

```bash
SKIP_ONE_NODE_SWEEP=1 bash slurm/submit_experiments.sh
```

Parametros modificables sin editar archivos:

```bash
MAX_ITER=20 TOL=1e-4 bash slurm/submit_experiments.sh
NODELIST=ventress MAX_ITER=30 bash slurm/submit_experiments.sh
MPI_LAUNCHER=mpirun bash slurm/submit_experiments.sh
DTYPE=float32 bash slurm/submit_experiments.sh
```

Por defecto se usa `DTYPE=float64` para que las normas de `W` y `H` sean mas
estables al variar procesos o threads. `float32` reduce memoria y puede ser mas
rapido, pero aumenta la sensibilidad a distintos ordenes de reduccion.

Cada job escribe:

- logs: `results/cluster/slurm_<job>_<id>.out` y `.err`;
- mediciones estructuradas: `results/cluster/json/*.json`.

## Procesar resultados

En el cluster o localmente:

```bash
cd ~/Tarea3
python scripts/process_results.py --input results/cluster/json --out-dir results/processed
```

Esto genera:

- `results/processed/results.csv`;
- `results/processed/tables.md`;
- graficos en `results/processed/plots/`.

## Descargar resultados

Desde la maquina local:

```bash
rsync -av grupo40-iic3533@kraken.ing.puc.cl:~/Tarea3/results/cluster/ results/cluster/
rsync -av grupo40-iic3533@kraken.ing.puc.cl:~/Tarea3/results/processed/ results/processed/
```

Luego regenerar el informe local:

```bash
python scripts/process_results.py --input results/cluster/json --out-dir results/processed
pandoc informe.md -o informe.pdf --pdf-engine=pdflatex
```

## Notas HPC usadas

- `--ntasks = pr * pc` controla la cantidad de procesos MPI.
- `--cpus-per-task = T` controla los threads de NumPy/BLAS por proceso.
- El job exporta `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `BLIS_NUM_THREADS` y `NUMEXPR_NUM_THREADS` para evitar oversubscription.
- `--ntasks-per-socket` se usa para comparar afinidad NUMA: un proceso por
  socket contra dos procesos compartiendo socket.
- No ejecutar el problema grande en el nodo login; siempre usar `sbatch`.
