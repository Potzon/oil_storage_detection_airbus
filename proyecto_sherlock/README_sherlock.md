# Detección de tanques en Sherlock 8

Detector de tanques de petróleo (dataset Airbus) con la instrucción `AI_detection` de Sherlock 8.50,
evaluado con el mismo protocolo que el proyecto Python: 20 imágenes de validación, tiles 640/512,
NMS, IoU ≥ 0.5, matching greedy y P/R/F1. Funciona en **modo Demo** (sin licencia) y en GPU.

## Contenido

| Fichero | Para qué |
|---|---|
| `sherlock_ai_evaluate.sh8` | Programa de **medición**: detecta en una imagen por ejecución y guarda las cajas |
| `sherlock_ai_demo.sh8` | Programa de **demo**: dibuja las cajas sobre la imagen (sin scripts) |
| `preparar_datos.bat` | Prepara las carpetas fijas que usan los programas (una vez por PC, sin Python) |
| `evaluate_sherlock_ai.py` | NMS entre tiles y métricas (P/R/F1, IoU) con el código de `src/evaluate.py` |
| `datos_val/` | Las 20 imágenes de validación (JPG originales), sus cajas reales y la licencia |
| `modelo/oil_detect_v1.mod` | Modelo YOLOX-S entrenado con Astrocyte (76 MB, no va en git) |
| `build_ai_sh8.py` | Genera los dos `.sh8` (solo hace falta si se cambia algo) |
| `js/ai_post.js` | Único script de `sherlock_ai_evaluate.sh8` (se incrusta en el `.sh8`) |
| `export_astrocyte.py`, `export_data.py`, `drive_model.py` | Datos de entrenamiento para Astrocyte, BMP en color y descarga del modelo |
| `results/sherlock_ai_val_results.json` | Resultados de la validación |

## Cómo ejecutarlo

```
proyecto_sherlock\preparar_datos.bat          # 1) una vez por PC
                                              # 2) en Sherlock: abrir sherlock_ai_evaluate.sh8 y pulsar Run once
                                              #    20 veces (una por imagen) o Run continuous
py -3.12 proyecto_sherlock/evaluate_sherlock_ai.py    # 3) métricas -> C:/sherlock_oil/sherlock_ai_results.json
```

**Rutas fijas.** Sherlock 8.50 no resuelve rutas relativas desde la carpeta del programa (usa la de su
instalación, `C:/Program Files/Teledyne/Sherlock8x64/Bin`; comprobado) y no abre rutas con caracteres no
ASCII. Por eso el programa lee y escribe en `C:/sherlock_oil` y carga el modelo de
`C:/astrocyte_oil/models`, y el `.sh8` es **idéntico en cualquier PC**. `preparar_datos.bat` crea esas
carpetas, copia las imágenes y el modelo, y borra los resultados de ejecuciones anteriores (si no hay BMP
en `datos_val/images_color/`, copia los JPG y Sherlock los decodifica; los BMP se generan con
`py -3.12 proyecto_sherlock/export_data.py` y son los que dieron los resultados de abajo).
Para usar otras rutas: `build_ai_sh8.py --data-dir ... --out-dir ... --model ...`.

El **modelo** se puede descargar con `py -3.12 proyecto_sherlock/drive_model.py download` (necesita
`pip install gdown`; comprueba el sha256 de `model_info.json`) si falta `modelo/oil_detect_v1.mod`.

Las imágenes son del split de **validación** (20 de 98; las otras 78 se usan para entrenar). Licencia del
dataset y del modelo derivado: CC BY-NC-SA 4.0, solo uso no comercial (ver `datos_val/LICENSE.txt`).

## Cómo está construido

Sherlock 8.50 solo carga en `AI_detection` modelos `.mod` exportados con **Astrocyte** (no ONNX), así que
se entrenó allí un detector con los mismos tiles que el YOLOv8n de Python:

1. `export_astrocyte.py` convierte los tiles YOLO (783 de train) al formato de importación de Astrocyte.
2. En Astrocyte (*Object Detection*): YOLOX-S, región 640×640, entrenamiento manual con early stopping
   (23 épocas, 8 min en una RTX 3060). Exportado con confianza 0.25, NMS 0.5 y máx. 300 detecciones.
   mAP interno de Astrocyte: 0.824 (optimista: sus tiles de validación se solapan con los de entrenamiento).
3. `sherlock_ai_evaluate.sh8` procesa **una imagen por ejecución**:

```
number:set                         iter = 0
while iter < 25                    1 iteración = 1 tile de 640x640 (el modelo solo acepta 640x640)
    number:remainder / integer_divide / multiply / min_2 / add   origen del tile -> centro del ROI
    if iter == 0
        timer_start                temporizador de Sherlock
        acquire                    siguiente imagen de la carpeta (fuente Directory, color)
    workspace_color32
        rectA  (ROI 640x640)
            AI_detection           inferencia YOLOX-S con oil_detect_v1.mod
    timer_elapsed                  tiempo desde el inicio de la imagen
    script post                    cajas locales al tile -> coordenadas de la imagen, a detections_ai/<id>.txt
    number:increment               iter + 1
```

   17 tipos distintos de instrucción de Sherlock y un único script. `AI_detection` devuelve
   `center`/`width`/`height` **locales al tile**, y no da confianza por caja, así que el NMS entre tiles
   (0.4) lo hace `evaluate_sherlock_ai.py` en orden de llegada.
4. `sherlock_ai_demo.sh8` (`build_ai_sh8.py --demo`) es igual pero con `mark_found_objects` activo y
   con el bucle **dentro** del workspace, que se ejecuta una vez, para que las cajas de todos los tiles se
   acumulen sobre la imagen. No lleva scripts ni temporizador ni guarda detecciones: no sirve para medir.

## Resultados (20 imágenes de validación, IoU ≥ 0.5)

| Método | Precisión | Recall | F1 | IoU medio | Tiempo/img |
|---|---|---|---|---|---|
| **Sherlock: YOLOX-S (Astrocyte, `AI_detection`)** | 0.756 | 0.779 | **0.767** | 0.739 | 0.26 s |
| Python: YOLOv8n (referencia) | 0.812 | 0.876 | 0.843 | 0.809 | 0.37 s |
| Python: blob refinado | 0.584 | 0.254 | 0.354 | 0.672 | 0.43 s |

tp 2587, fp 837, fn 736 sobre 3 323 tanques. El tiempo de YOLOX-S es el del temporizador de Sherlock
(lectura de la imagen + 25 tiles) sin la carga del modelo, que tarda 5–20 s según el arranque y solo ocurre
en la primera imagen. El detector de Sherlock queda a ≈ 0.08 de F1 del YOLOv8n de Python: es otro modelo
(YOLOX-S, otro entrenamiento) y la comparación es "detector de aprendizaje profundo dentro de Sherlock"
frente al de Python, no una réplica exacta.
