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
| **Sherlock: YOLOX-S (Astrocyte, `AI_detection`)** | 0.756 | 0.779 | **0.767** | 0.739 | 0.20 s |
| Python: YOLOv8n (referencia) | 0.812 | 0.876 | 0.843 | 0.809 | 0.37 s |

El tiempo de YOLOX-S excluye la carga del modelo (≈ 5 s, una sola vez); incluida, la media es
0.44 s/img. JSON en `results/sherlock_ai_val_results.json`.

Sherlock alcanza ≈ 80 % del F1 de Python: más precisión y mejor IoU, pero menos recall (sin
CLAHE ni filtro de convexidad se pierden tanques de bajo contraste). El filtro de densidad no
mejora el F1, igual que en Python (+0.001 allí, −0.006 aquí). Calibración en
`results/sherlock_calibracion_train_ronda3.json` (el F1 en train fue 0.316, en val 0.278: gap
normal con solo 12 imágenes de tuning).

## Detección con aprendizaje profundo en Sherlock (`sherlock_ai.sh8`)

Sherlock 8.50 no puede cargar un YOLOv8 en ONNX: su instrucción `AI_detection` solo admite modelos
`.mod` exportados con **Astrocyte** (la herramienta de entrenamiento de Teledyne). Por eso se
entrenó allí un detector con los mismos tiles que YOLOv8n y se desplegó en Sherlock:

1. `export_astrocyte.py` convierte los tiles YOLO (783 train) al formato de importación de Astrocyte
   (un `.txt` por imagen: `clase  X1 Y1 X2 Y2`, separado por tabulador).
2. En Astrocyte (módulo *Object Detection*): YOLOX-S, región 640×640, entrenamiento manual con
   early stopping (23 épocas, 8 min en una RTX 3060). Modelo exportado `oil_detect_v1.mod`
   (confianza 0.25, NMS 0.5, máx. 300 detecciones). mAP interno de Astrocyte: 0.824 (optimista,
   sus tiles de validación se solapan con los de entrenamiento).
3. `build_ai_sh8.py` genera `sherlock_ai.sh8`: bucle por imagen y tile 640/512 (imagen en color),
   `AI_detection` en un ROI, NMS entre tiles (0.4) y la misma evaluación que el resto.

```bash
py -3.12 proyecto_sherlock/export_data.py --color     # añade images_color/ (BMP en color)
py -3.12 proyecto_sherlock/build_ai_sh8.py            # genera sherlock_ai.sh8
```

Notas: `AI_detection` ejecuta en modo Demo (sin licencia) y en GPU. Sus salidas
`center`/`width`/`height` son **locales al tile** (hay que sumar el origen). No expone una
confianza por caja, así que el NMS entre tiles va en orden de llegada, no por puntuación como en
Python. Es otro modelo (YOLOX-S, no YOLOv8n) con otro entrenamiento: la comparación es
"detector de aprendizaje profundo dentro de Sherlock" frente al de Python, no una réplica exacta.

### Compartir el modelo entre equipos (Google Drive)

El `.mod` (76 MB) no va en git. Se sube a Drive una vez y en git queda solo `model_info.json`
(tamaño, sha256 y enlace), que sirve para descargarlo y comprobar que no está corrupto:

```bash
# quien lo publica: subir C:/astrocyte_oil/models/oil_detect_v1.mod a Drive, compartirlo y registrar el enlace
py -3.12 proyecto_sherlock/drive_model.py publish --url "<enlace de Drive>"
# en el otro PC
py -3.12 -m pip install gdown
py -3.12 proyecto_sherlock/drive_model.py download      # -> C:/astrocyte_oil/models/, sha256 verificado
py -3.12 proyecto_sherlock/drive_model.py verify        # si se descargó a mano desde el navegador
```

Para no dejar el enlace en el repositorio: `publish --no-link` (guarda solo tamaño y sha256) y quien
descarga define la variable `OIL_MODEL_URL` (o pasa `--url`); el enlace se comparte por chat.

`gdown` necesita el enlace como "cualquiera con el enlace"; si solo se comparte con compañeros,
se descarga desde el navegador y se usa `verify`. El modelo deriva de un dataset CC BY-NC-SA 4.0
(solo uso no comercial): conviene limitar quién tiene el enlace.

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
- YOLOv8n: sigue en Python (`results/yolo_metrics.json`) como referencia; en Sherlock se usa
  YOLOX-S entrenado con Astrocyte (ver sección anterior).
- Hough tileado: pendiente, lo realizará otro miembro del equipo.

Verificado con Node contra el código Python: filtro de densidad, matching e IoU dan resultados
idénticos; los orígenes de tile coinciden. Lo que depende del motor de Sherlock (lectura de las
salidas de `connectivity_binary`, `ve.fileA.file`, tamaño del workspace) solo se puede verificar
ejecutándolo.

## Parámetros ajustables

Al inicio de `js/lib.js` (`BLOB`, `DENSITY`, `MAX_IMAGES`). Tras editarlo, volver a ejecutar
`build_sh8.py`.
