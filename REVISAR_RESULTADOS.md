# Revisar resultados manana

## 1. Ver estado de los jobs

Desde el laptop:

```bash
ssh grupo40-iic3533@kraken.ing.puc.cl 'squeue -u grupo40-iic3533'
ssh grupo40-iic3533@kraken.ing.puc.cl 'sacct -u grupo40-iic3533 -S 2026-06-18 --format=JobID,JobName,State,ExitCode,Elapsed,NodeList'
```

Esperar hasta que los jobs `4082-4096` y `4099-4103` aparezcan como
`COMPLETED`. Que no aparezcan en `squeue` solo significa que terminaron; usar
`sacct` para saber si terminaron bien.

## 2. Revisar errores y contar resultados

```bash
ssh grupo40-iic3533@kraken.ing.puc.cl 'cd ~/Tarea3 && find results/cluster -name "*.err" -size +0c -print'
ssh grupo40-iic3533@kraken.ing.puc.cl 'cd ~/Tarea3 && find results/cluster/json -name "c*.json" | wc -l'
```

El segundo comando debe mostrar `20`. Si el primero no imprime nada, no hay
archivos de error con contenido.

## 3. Descargar y procesar

```bash
cd ~/Computacion\ de\ alto\ rendimiento/Tarea3
rsync -av grupo40-iic3533@kraken.ing.puc.cl:~/Tarea3/results/cluster/ results/cluster/
python3 scripts/process_results.py --input results/cluster/json --out-dir results/processed
```

Las tablas y figuras quedaran en `results/processed/`.
