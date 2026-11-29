# Detección de tanques en Sherlock 8

`sherlock.sh8` ejecuta en Sherlock el mismo protocolo de evaluación que el proyecto Python
(20 imágenes de validación, tiles 640/512, NMS 0.3, IoU ≥ 0.5, matching greedy, P/R/F1).
Funciona en **modo Demo** (sin licencia): solo carga imágenes desde fichero.

## Uso

```bash
py -3.12 proyecto_sherlock/export_data.py      # una vez: datos en C:/sherlock_oil
py -3.12 proyecto_sherlock/build_sh8.py        # regenera sherlock.sh8 desde js/*.js
```

Mismo protocolo que en Python: calibrar sobre *train*, congelar, evaluar una vez sobre *val*.

1. **Calibración** (12 imágenes de train, las mismas que usa el grid search de Python): abrir
   `sherlock_calibracion_train.sh8` y pulsar **Run once**. Prueba a la vez seis mínimos de
   `form_factor` (0.3 … 0.8); resultados en `C:/sherlock_oil_train/sherlock_results.json` y
   la línea `MEJOR …` en Monitor.
2. Regenerar con el mejor valor: `py -3.12 proyecto_sherlock/build_sh8.py --ff-grid <valor>`.
3. **Evaluación**: abrir `sherlock.sh8` (20 imágenes de val, 11 000 iteraciones) y pulsar
   **Run once**. Resultados en `C:/sherlock_oil/sherlock_results.json`.

Progreso en la ventana **Monitor** y en `run_log.txt` de la carpeta de datos.

## Cómo está construido

Todo el procesado está en **instrucciones del programa**; llamar a `connectivity_binary` desde
JavaScript (`vp.pm`) cierra Sherlock 8.50 (error nativo en `ipeinstrplugins.dll`), por eso no
se usa.

```
script init                     reinicia ficheros de trabajo y variables
while iter < n_iter             1 iteración = (imagen, tile 640x640, umbral)
    script pre                  mueve el ROI, fija el umbral, cambia de imagen si toca
    if new_img > 0 -> acquireA  carga la imagen 2560x2560 desde fileA
    workspace_mono8A
        rectA (ROI, modify_image = false)
            equalizeA  ->  thresholdA  ->  connectivity_binaryA
    script post                 acumula blobs; al cerrar tile/imagen: agrupa, NMS, densidad, IoU
script final                    P/R/F1 -> sherlock_results.json
```

`js/lib.js` (configuración y utilidades) se antepone a cada script en `build_sh8.py`, porque cada
instrumento de script tiene su propio contexto. El estado entre iteraciones va en las variables
`iter`, `n_iter`, `new_img`, `t_img` y en ficheros `work_*.txt`.

## Resultados (20 imágenes de validación, IoU ≥ 0.5)

Configuración calibrada solo con 12 imágenes de train (`form_factor` ≥ 0.77, área ≥ 60) y
evaluada **una única vez** en val. JSON en `results/sherlock_val_results.json`.

| Método | Precisión | Recall | F1 | IoU medio | Tiempo/img |
|---|---|---|---|---|---|
| Python: blob refinado | 0.584 | 0.254 | 0.354 | 0.672 | 0.43 s |
| Python: blob + densidad | 0.626 | 0.248 | 0.355 | 0.671 | 0.43 s |
| **Sherlock: blob** | 0.633 | 0.183 | **0.284** | 0.732 | 1.38 s |
| **Sherlock: blob + densidad** | 0.715 | 0.173 | **0.278** | 0.731 | 1.38 s |
| Python: YOLOv8n (referencia) | 0.812 | 0.876 | 0.843 | 0.809 | 0.37 s |

Sherlock alcanza ≈ 80 % del F1 de Python: más precisión y mejor IoU, pero menos recall (sin
CLAHE ni filtro de convexidad se pierden tanques de bajo contraste). El filtro de densidad no
mejora el F1, igual que en Python (+0.001 allí, −0.006 aquí). Calibración en
`results/sherlock_calibracion_train_ronda3.json` (el F1 en train fue 0.316, en val 0.278: gap
normal con solo 12 imágenes de tuning).

## Métodos

| Método | Implementación |
|---|---|
| `blob` | `equalize` + barrido de umbrales 10..220 (paso 10) + `connectivity_binary` + filtro de área / `form_factor` (mínimo calibrado) + agrupación entre umbrales (repetibilidad ≥ 2, distancia < 10 px) |
| `blob_density` | `blob` + filtro de densidad (radio 300, ≥ 2 vecinos) |

Hough tileado, que sí funciona desde `vp.pm`, queda pendiente de validar el blob.

## Diferencias respecto a Python (los números no serán idénticos)

- CLAHE no existe en Sherlock: se usa `equalize` global por tile.
- No hay `SimpleBlobDetector`: se emula (sin filtro de convexidad). El `form_factor` de Sherlock
  no equivale a la circularidad de OpenCV (en tanques reales: mediana 0.65, p95 0.85), por eso
  su mínimo se calibra en vez de usar 0.8.
- Los centroides de `connectivity_binary` vienen en coordenadas de la imagen completa (no del tile).
- El NMS respeta el orden de llegada; Python deja indefinido el desempate con puntuaciones iguales
  (en pruebas con datos reales, 1–5 cajas de diferencia por imagen).
- Contornos, watershed y DoG no se portan (sin instrucción equivalente o demasiado lentos).
- YOLOv8n: el entrenamiento y la inferencia siguen en Python (`results/yolo_metrics.json`).

Verificado con Node contra el código Python: filtro de densidad, matching e IoU dan resultados
idénticos; los orígenes de tile coinciden. Lo que depende del motor de Sherlock (lectura de las
salidas de `connectivity_binary`, `ve.fileA.file`, tamaño del workspace) solo se puede verificar
ejecutándolo.

## Parámetros ajustables

Al inicio de `js/lib.js` (`BLOB`, `DENSITY`, `MAX_IMAGES`). Tras editarlo, volver a ejecutar
`build_sh8.py`.
