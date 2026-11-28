# Detección de tanques en Sherlock 8

`sherlock.sh8` ejecuta en Sherlock el mismo protocolo de evaluación que el proyecto Python
(20 imágenes de validación, tiles 640/512, NMS 0.3, IoU ≥ 0.5, matching greedy, P/R/F1).
Funciona en **modo Demo** (sin licencia): solo carga imágenes desde fichero.

## Uso

```bash
py -3.12 proyecto_sherlock/export_data.py      # una vez: datos en C:/sherlock_oil
py -3.12 proyecto_sherlock/build_sh8.py        # regenera sherlock.sh8 desde detector.js
```

1. Abrir `sherlock.sh8` en Sherlock y pulsar **Run once**.
2. Seguir el progreso en la ventana **Monitor** (una línea por imagen y método).
3. Al terminar, los resultados quedan en `C:/sherlock_oil/sherlock_results.json`.

Primera prueba rápida: `build_sh8.py --max-images 1`.

## Métodos

| Método | Implementación en Sherlock |
|---|---|
| `blob` | `equalize` + barrido de umbrales 10..220 + `connectivity_binary` + filtro de área / `form_factor` + agrupación entre umbrales (repetibilidad ≥ 2) |
| `blob_density` | `blob` + filtro de densidad (radio 300, ≥ 2 vecinos) |
| `hough_tiled` | `equalize` + `median` + `hough_circle` por tile |

## Diferencias respecto a Python (los números no serán idénticos)

- CLAHE no existe en Sherlock: se usa `equalize` global por tile.
- No hay `SimpleBlobDetector`: se emula (sin filtro de convexidad). `min_circularity` ↔ `form_factor`.
- `hough_circle` no tiene `param1/param2` de OpenCV; solo radios, distancia mínima y suavizado.
- Contornos, watershed y DoG no se portan (sin instrucción equivalente o demasiado lentos en script).
- YOLOv8n: el entrenamiento y la inferencia siguen en Python (`results/yolo_metrics.json`).

## Parámetros ajustables

Al inicio de `detector.js` (`BLOB`, `DENSITY`, `HOUGH`, `METHODS`, `MAX_IMAGES`). Tras editarlo,
volver a ejecutar `build_sh8.py`.
