---
title: "IIC3533 - Tarea 3: NMF distribuida con MPI y NumPy"
author: "Grupo 40"
date: "Junio 2026"
geometry: margin=2.4cm
---

# Resumen

Se implemento una version distribuida de factorizacion de matrices no negativas
(NMF) por minimos cuadrados alternados (ALS). La matriz no negativa
\(A \in R^{m \times n}\) se distribuye en una grilla MPI 2D de procesos
\(p_r \times p_c\). Cada proceso \((i,j)\) almacena solamente el bloque
\(A_{ij}\), las filas \(W_i\) de \(W\) y las filas \(H_j\) de \(H\).

La paralelizacion es hibrida: MPI comunica bloques entre procesos con memoria
distribuida, mientras que NumPy delega productos densos y sistemas lineales a
BLAS multithread dentro de cada proceso. Por defecto se usa `float64` en la
version distribuida, porque en las pruebas locales `float32` mantuvo el error
de reconstruccion pero produjo variaciones mayores en las normas de \(W\) y
\(H\) al cambiar el numero de threads. La matriz \(A\) se genera con el mismo
patron determinista del codigo serial y luego se promueve a `float64`.

# Conceptos del curso aplicados

El diseno sigue el modelo SPMD de MPI visto en las clases de memoria
distribuida: todos los procesos ejecutan el mismo programa, se distinguen por
su `rank` y no comparten memoria. La comunicacion es explicita mediante
colectivas MPI, evitando implementar manualmente arboles de mensajes punto a
punto.

Se usan comunicadores personalizados con `comm.Split`:

```python
i = rank // pc
j = rank % pc
row_comm = comm.Split(i, j)
col_comm = comm.Split(j, i)
```

Asi, `row_comm` agrupa procesos que comparten fila de bloques de \(A\), y
`col_comm` agrupa procesos que comparten columna. Esto replica la estrategia de
distribucion 2D de matriz-vector de las clases: computo local con NumPy y
reducciones por filas o columnas segun la direccion de la suma.

El modelo de costos de colectivas usa los parametros de clase \(\alpha\)
latencia, \(\beta\) costo por dato y \(\gamma\) costo de computo. Para una
distribucion 2D, la comunicacion dominante baja respecto a particionar solo por
filas o solo por columnas. En esta tarea, las reducciones de \(AH\) comunican
bloques de tamano \((m/p_r)k\) sobre `row_comm`, y las reducciones de
\(A^TW\) comunican bloques de tamano \((n/p_c)k\) sobre `col_comm`.

La ejecucion en cluster usa SLURM como gestor de recursos. `--ntasks` controla
procesos MPI, `--cpus-per-task` controla threads de BLAS/NumPy y
`--ntasks-per-socket` permite estudiar afinidad NUMA. Para evitar
oversubscription se exportan `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS`, `BLIS_NUM_THREADS` y `NUMEXPR_NUM_THREADS` con el valor de
`$SLURM_CPUS_PER_TASK`.

# Algoritmo implementado

El archivo principal es `nmf_distributed.py`. Para una grilla \(p_r \times p_c\)
el proceso \((i,j)\) almacena:

- \(A_{ij}\), bloque local de \(A\);
- \(W_i\), filas de \(W\) asociadas al bloque de filas \(i\);
- \(H_j\), filas de \(H\) asociadas al bloque de columnas \(j\).

Las subrutinas distribuidas son:

| Subrutina | Computo local | Colectiva |
|---|---|---|
| \(H^T H\) | \(H_j^T H_j\) | `row_comm.Allreduce(SUM)` |
| \(W^T W\) | \(W_i^T W_i\) | `col_comm.Allreduce(SUM)` |
| \(AH\) | \(A_{ij}H_j\) | `row_comm.Allreduce(SUM)` |
| \(A^T W\) | \(A_{ij}^T W_i\) | `col_comm.Allreduce(SUM)` |
| Error | \(\|A_{ij}-W_iH_j^T\|_F^2\) | `COMM_WORLD.Allreduce(SUM)` |

Despues de calcular \(GH = H^T H\) y \(W_f = AH\), cada proceso resuelve
\((GH + \epsilon I)X = W_f^T\) y actualiza \(W_i = \max(0, X^T)\). Analogamente
se calcula \(GW = W^T W\), \(H_f = A^T W\), y se actualiza
\(H_j = \max(0, X^T)\). Se agrega \(\epsilon I\) con \(\epsilon=10^{-8}\) para
evitar fallas numericas si el sistema queda mal condicionado.

La norma de reconstruccion se calcula por bloques de filas para no materializar
temporales grandes cuando \(A\) es de tamano \(20000 \times 5000\). La medicion
de tiempo usa `MPI.Wtime()` y `comm.Barrier()` antes y despues del ALS.

# Reproducibilidad

La matriz \(A\) se genera de forma determinista por bloque. Para cada fila
global \(r\), el ruido usa la semilla `seed * 1000 + r`, igual que el serial.
Las matrices iniciales \(W_0\) y \(H_0\) usan semillas fijas 99 y 999,
respectivamente. Para que `float64` no cambie la inicializacion logica respecto
al serial, primero se genera en `float32` y luego se promueve a `float64`.

Las normas globales se reportan sin doble conteo: \(W_i\) esta replicada en
procesos de la misma fila y \(H_j\) en procesos de la misma columna, por lo que
solo se suma \(W_i\) en `col == 0` y \(H_j\) en `row == 0`.

En validacion local de tamano completo, `float64` mantuvo las normas finales
estables al cambiar de 1 a 4 threads:

| Corrida | dtype | p | T | iter | tiempo total [s] | error rel. | norm_W | norm_H |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| local_full64_1x1_T1 | float64 | 1 | 1 | 5 | 3.9328 | 5.715e-2 | 26.3882 | 13395.10 |
| local_full64_1x1_T4 | float64 | 1 | 4 | 5 | 3.6018 | 5.715e-2 | 26.3882 | 13395.10 |

En cambio, las corridas `float32` mantuvieron error relativo similar pero
mostraron mayor variacion en \(\|H\|_F\). Por eso se eligio `float64` para los
experimentos oficiales, aceptando el mayor costo de memoria y computo.

# Validacion funcional MPI

El cluster no ejecuto los jobs SLURM durante esta sesion por prioridad de cola,
pero si se valido la logica MPI con `mpirun` en el login usando un problema
pequeno. La comparacion relevante es:

| Caso | grilla | p | T | m | n | k | iter | error rel. | norm_A | norm_W | norm_H |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| serial/local p=1 | 1x1 | 1 | 1 | 80 | 40 | 5 | 5 | 4.6200e-2 | 77.8254 | 8.7962 | 14.8447 |
| MPI remoto | 2x2 | 4 | 1 | 80 | 40 | 5 | 5 | 4.6199e-2 | 77.8254 | 8.7968 | 14.8447 |

El error relativo y las normas coinciden a redondeo, lo que valida que:

- la generacion por bloques de \(A\) es consistente;
- las reducciones por `row_comm` y `col_comm` producen los mismos factores que
  la version no distribuida;
- la norma global evita doble conteo de \(W\) y \(H\).

# Experimentos SLURM

El barrido oficial se envia con:

```bash
bash slurm/submit_experiments.sh
```

Parametros del problema:

- \(m = 20000\), \(n = 5000\), \(k = 20\);
- tolerancia \(10^{-4}\);
- maximo de 30 iteraciones;
- `float64`;
- particion `hpc-iic3533`;
- memoria `--mem=4G`;
- tiempo maximo `00:15:00`.

Configuraciones del enunciado:

| cfg | \(p_r\) | \(p_c\) | T | nodos |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 1, 2, 4 | 1 |
| 1 | 2 | 1 | 1, 2, 4 | 1 |
| 2 | 1 | 2 | 1, 2, 4 | 1 |
| 3 | 2 | 2 | 1, 2, 4 | 1, 1, 2 |
| 4 | 4 | 1 | 1, 2, 4 | 1, 1, 2 |
| 5 | 1 | 4 | 1, 2, 4 | 1, 1, 2 |

Ademas se enviaron dos variantes NUMA con \(p_r=2\), \(p_c=1\), \(T=2\):

- `--ntasks-per-socket=1`: un proceso por socket;
- `--ntasks-per-socket=2`: dos procesos en el mismo socket.

Durante esta sesion, los jobs quedaron pendientes por prioridad de Slurm. La
evidencia esta en `results/cluster/jobs_submitted.txt` y
`results/cluster/queue_snapshot.txt`. Los jobs oficiales enviados fueron
`3093` a `3112`; el smoke SLURM corto fue `3092`.

# Resultados disponibles

Los resultados locales y el smoke MPI ya procesados estan en:

- `results/processed/results.csv`;
- `results/processed/tables.md`;
- `results/processed/plots/`.

La tabla generada al momento de este informe es:

```text
local_full64_1x1_T1: m=20000 n=5000 k=20 p=1 T=1 iter=5 tiempo_iter=0.7866s error_rel=5.715e-2
local_full64_1x1_T4: m=20000 n=5000 k=20 p=1 T=4 iter=5 tiempo_iter=0.7204s error_rel=5.715e-2
remote_login_2x2_T1: m=80 n=40 k=5 p=4 T=1 iter=5 tiempo_iter=0.001753s error_rel=4.620e-2
```

![Tiempo total](results/processed/plots/time_total.png)

![Tiempo por iteracion](results/processed/plots/time_per_iter.png)

![Perfil de fases](results/processed/plots/profile_best.png)

# Analisis de rendimiento

En la validacion de tamano completo con un proceso, `T=4` fue levemente mas
rapido que `T=1` en tiempo total por iteracion. La mejora no fue cercana a 4x,
lo que es consistente con las clases de memoria compartida: BLAS acelera los
productos densos, pero el algoritmo tambien ejecuta reconstruccion para medir
error, asignaciones de memoria, solves pequenos y trafico de memoria que no
escala linealmente con threads.

El perfil local de la mejor corrida `float64` muestra que la fase de error fue
la mas costosa. Esto ocurre porque calcular
\(\|A_{ij}-W_iH_j^T\|_F\) requiere reconstruir bloques densos del mismo orden de
costo que los productos principales. Despues del error, las fases dominantes
son \(AH\) y \(A^TW\), ambas productos matriz-matriz BLAS nivel 3. Los solves
son pequenos, de tamano \(k \times k\), y no dominan.

Para el barrido oficial se espera que la forma de la grilla afecte el tiempo,
especialmente entre configuraciones con 4 procesos:

- `4x1`: comunica principalmente \(n k\) en `col_comm`; como \(n=5000\), el
  volumen es menor.
- `1x4`: comunica principalmente \(m k\) en `row_comm`; como \(m=20000\), el
  volumen es mayor.
- `2x2`: balancea ambas direcciones, comunicando aproximadamente
  \((m/2)k\) y \((n/2)k\).

Como \(m > n\), se espera que `4x1` o `2x2` sean mejores que `1x4`, siempre que
el costo de comunicacion no quede oculto por el computo BLAS local.

Respecto a NUMA, se espera que `--ntasks-per-socket=1` sea mejor o igual que
`--ntasks-per-socket=2`, porque reparte los procesos entre sockets y reduce
contencion de ancho de banda de memoria. Si ambos procesos quedan en el mismo
socket, compiten por cache, controlador de memoria y ancho de banda local.

# Como completar tablas oficiales cuando termine Slurm

Cuando los jobs `3093-3112` terminen:

```bash
rsync -av grupo40-iic3533@kraken.ing.puc.cl:~/Tarea3/results/cluster/ results/cluster/
python scripts/process_results.py --input results/cluster/json --out-dir results/processed
pandoc informe.md -o informe.pdf --pdf-engine=pdflatex
```

Si se quiere incluir tambien las validaciones locales:

```bash
python scripts/process_results.py \
  --input results/cluster/json \
  --input results/smoke \
  --out-dir results/processed
```

# Conclusiones

La implementacion cumple la estructura distribuida pedida: grilla MPI 2D,
comunicadores por fila y columna, colectivas optimizadas, computo local con
NumPy/BLAS multithread y medicion con `MPI.Wtime()`. La validacion MPI pequena
reproduce el resultado serial a redondeo, y la validacion de tamano completo
confirma que el problema cabe en memoria con la estrategia por bloques.

La decision mas relevante fue usar `float64` por defecto para mejorar
reproducibilidad entre configuraciones. El costo extra es aceptable bajo el
limite de 4 GB porque incluso \(A\) completa en un proceso ocupa alrededor de
800 MB en `float64`. Los jobs oficiales quedaron enviados al cluster; el unico
bloqueo restante para reemplazar esta seccion de resultados por tablas
oficiales es la prioridad de la cola Slurm.
