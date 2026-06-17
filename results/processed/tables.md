# Tablas de resultados NMF

Archivos procesados: 8

## Resumen por corrida

| label | tipo | dtype | pr | pc | T | p | CPUs | nodos | iter | tiempo_total_s | tiempo_iter_s | error_rel | norm_A | norm_W | norm_H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| local_full_1x1_T1 | local_full | float32 | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 3.9475 | 7.895e-01 | 5.717e-02 | 50995.78 | 26.3795 | 12675.31 |
| local_full_1x1_T2 | local_full | float32 | 1 | 1 | 2 | 1 | 2 | 1 | 5 | 3.6036 | 7.207e-01 | 5.716e-02 | 50995.78 | 26.3727 | 13472.45 |
| local_full_1x1_T4 | local_full | float32 | 1 | 1 | 4 | 1 | 4 | 1 | 5 | 3.4840 | 6.968e-01 | 5.716e-02 | 50995.78 | 26.3753 | 13349.91 |
| local_full64_1x1_T1 | local_full64 | float64 | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 3.9328 | 7.866e-01 | 5.715e-02 | 50995.78 | 26.3882 | 13395.10 |
| local_full64_1x1_T4 | local_full64 | float64 | 1 | 1 | 4 | 1 | 4 | 1 | 5 | 3.6018 | 7.204e-01 | 5.715e-02 | 50995.78 | 26.3882 | 13395.10 |
| 1x1_T1 | local_or_manual | float32 | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 2.066e-03 | 4.132e-04 | 4.620e-02 | 77.8254 | 8.7962 | 14.8447 |
| 1x1_T1 | local_or_manual | float32 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 3.589e-04 | 1.795e-04 | 1.890e-01 | 34.3214 | 2.8965 | 44.4288 |
| remote_login_2x2_T1 | mpi_smoke | float64 | 2 | 2 | 1 | 4 | 4 | 1 | 5 | 8.765e-03 | 1.753e-03 | 4.620e-02 | 77.8254 | 8.7968 | 14.8447 |

## Perfil de la mejor corrida

Mejor corrida por tiempo por iteracion: `local_full64_1x1_T4`.

| fase | tiempo_s | porcentaje |
| --- | --- | --- |
| gram_H | 9.949e-04 | 2.762e-02 |
| AH | 6.181e-01 | 17.1602 |
| solve_W | 3.691e-02 | 1.0247 |
| gram_W | 2.663e-03 | 7.394e-02 |
| ATW | 5.550e-01 | 15.4092 |
| solve_H | 9.765e-03 | 2.711e-01 |
| error | 2.3783 | 66.0312 |

