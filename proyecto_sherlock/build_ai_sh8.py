"""Genera sherlock_ai_evaluate.sh8 (y sherlock_ai_demo.sh8): deteccion de tanques con AI_detection (modelo Astrocyte .mod).

Una ejecucion (Run once) procesa UNA imagen: la fuente de imagen "Directory" de Sherlock avanza sola
a la siguiente imagen de la carpeta en cada ejecucion (20 pulsaciones, o Run continuous).

sherlock_ai_evaluate.sh8 (medicion)
    number:set                           iter = 0
    while iter < 25                      1 iteracion = 1 tile 640x640 (el modelo solo acepta 640x640)
        number:remainder/integer_divide/multiply/min_2/add   origen del tile -> centro del ROI
        if iter == 0                     (solo el primer tile)
            timer_startA                 temporizador de Sherlock
            acquireA                     siguiente imagen de la carpeta (fuente dirA), en color
        workspace_color32A
            rectA (ROI 640x640)
                AI_detectionA            inferencia YOLOX-S (GPU) con oil_detect_v1.mod
        timer_elapsedA                   tiempo desde el inicio de la imagen
        script post                      guarda las cajas (coordenadas globales) en detections_ai/<id>.txt
        number:increment                 iter + 1

sherlock_ai_demo.sh8 (--demo, para demos): sin scripts ni temporizador. AI_detection dibuja las cajas y
el bucle va DENTRO del workspace, que se ejecuta una vez, asi las cajas de todos los tiles se acumulan.

El NMS entre tiles y las metricas (P/R/F1, IoU) las calcula evaluate_sherlock_ai.py con el mismo
codigo que el proyecto Python (src/evaluate.py).

Uso:  python proyecto_sherlock/build_ai_sh8.py [--demo] [--data-dir C:/sherlock_oil] [--model ruta.mod]
Datos: export_data.py --color  (carpeta images_color con las 20 imagenes de validacion)
"""
import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
IMG_SIZE = 2560


# --- helpers para escribir el JSON de un programa .sh8 (instrucciones, contenedores, scripts) ---
def num(v):
    return {"number": v}


def boolean(v):
    return {"bool": v}


def instr(iid, name, **props):
    data = {"name": name, "enabled": boolean(True)}
    data.update(props)
    return {"data": data, "id": iid, "instr": name}


def container(iid, name, children, code=None, **props):
    data = {"name": name, "enabled": boolean(True), "children": children}
    if code is not None:
        data["code"] = {"script": code}
    data.update(props)
    return {"data": data, "id": iid, "instr": name}


def script(name, js):
    return {"data": {"code": {"script": js}, "enabled": boolean(True), "name": name},
            "id": "system:script", "instr": name}


def acquire_instr():
    return {"data": {"bytespp": num(1), "enabled": boolean(True), "height": num(IMG_SIZE),
                     "image_source": {"supl": "fileA.handle"}, "name": "acquireA",
                     "status": boolean(True), "timeout": num(20000), "width": num(IMG_SIZE)},
            "id": "image:acquire", "instr": "acquireA"}


def roi_rect(children):
    return {
        "data": {
            "a": num(0), "children": children, "cx": num(320), "cy": num(320),
            "h": num(640), "w": num(640), "interpolation": num(1),
            "mask_input": boolean(False), "mask_output": boolean(False),
            "modify_image": boolean(False), "name": "rectA", "pass": boolean(True),
            "plugin_data": {"mask_descr": {"invert": False}},
            "proc_slots": {"boolvector": [True] + [False] * 14}, "tolerance": [],
            "userdata": {"image": {"showInProgramTree": False},
                         "parent_image": {"showInProgramTree": False},
                         "pass": {"showInProgramTree": False}},
        },
        "id": "roi:rectangle", "instr": "rectA",
    }


def workspace(children):
    return {
        "data": {
            "background_mode": num(0), "background_value": num(0), "children": children,
            "display_palette": num(0), "enabled": boolean(True), "executed_by_thread": {"string": "Worker"},
            "grid_size": num(50), "interpolation": num(1), "name": "workspace_mono8A",
            "pass": boolean(True), "plugin_data": {"overlay_data": ""}, "show_grid": boolean(False),
            "src_image": {"supl": "acquireA.image"}, "tolerance": [],
            "userdata": {"handle": {"showInProgramTree": False}, "image": {"showInProgramTree": False},
                         "pass": {"showInProgramTree": False},
                         "window_geometry": {"hScroll": 0, "height": 580, "maximized": False,
                                             "minimized": False, "posx": 0, "posy": 0, "vScroll": 0,
                                             "width": 680, "zoom": 1}},
        },
        "id": "system:imageworkspace_m8", "instr": "workspace_mono8A",
    }


def number_var(name, value=0):
    return {"create_id": "number", "name": name, "value": num(value)}



def link(src):
    return {"number": 0, "supl": src}          # entrada enlazada a la salida "instr.salida" de otra instruccion


def main():
    ap = argparse.ArgumentParser()
    # Rutas FIJAS (iguales en todos los PCs): Sherlock resuelve las rutas relativas desde su carpeta de
    # instalacion, no desde la del programa, y no abre rutas con caracteres no ASCII. preparar_datos.bat crea todo.
    ap.add_argument("--data-dir", default="C:/sherlock_oil", help="carpeta con images_color/ (la rellena preparar_datos.bat)")
    ap.add_argument("--out-dir", default="C:/sherlock_oil", help="donde el programa guarda detections_ai/ y times_ai.txt")
    ap.add_argument("--model", default="C:/astrocyte_oil/models/oil_detect_v1.mod", help="modelo .mod de Astrocyte")
    ap.add_argument("--demo", action="store_true",
                    help="variante de demo: AI_detection dibuja las cajas, sin scripts (sherlock_ai_demo.sh8)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = str(HERE / ("sherlock_ai_demo.sh8" if args.demo else "sherlock_ai_evaluate.sh8"))
    for p in (args.data_dir, args.out_dir, args.model):
        if not p.isascii():
            print(f"AVISO: la ruta {p} tiene caracteres no ASCII y Sherlock no la abrira (renombra la carpeta)")

    data_dir = args.data_dir.replace("/", chr(92))
    out_dir = args.out_dir.replace("/", chr(92))
    post_js = (HERE / "js" / "ai_post.js").read_text(encoding="utf-8").replace("@OUT_DIR@", out_dir.replace(chr(92), chr(92) * 2))

    acquire = acquire_instr()
    acquire["data"]["bytespp"] = num(4)                       # imagen en color (32 bit)
    acquire["data"]["image_source"] = {"supl": "dirA.handle"}    # fuente Directory
    acquire["data"]["timeout"] = num(5000)

    detection = instr(
        "algorithm:AI_detection", "AI_detectionA",
        model={"string": args.model}, candidate_number_max=num(300),
        confidence_threshold=num(0.25), overlap_threshold=num(0.5),
        mark_found_objects=boolean(args.demo),
    )
    roi = roi_rect([detection])
    roi["data"]["cx"] = link("roi_cxA.sum")                     # el ROI sigue al tile actual
    roi["data"]["cy"] = link("roi_cyA.sum")
    ws = workspace([roi])
    ws["id"] = "system:imageworkspace_c32"
    ws["instr"] = ws["data"]["name"] = "workspace_color32A"

    # origen del tile (columna, fila de 5x5; paso 512; el ultimo tile acaba en 2560) -> centro del ROI
    tile_ops = [
        instr("number:remainder", "tile_colA", numerator=link("iter.value"), denominator=num(5),
                remainder=num(0)),
        instr("number:integer_divide", "tile_rowA", numerator=link("iter.value"), denominator=num(5),
                quotient=num(0)),
        instr("number:multiply", "tile_x0A", n1=link("tile_colA.remainder"), n2=num(512), product=num(0)),
        instr("number:multiply", "tile_y0A", n1=link("tile_rowA.quotient"), n2=num(512), product=num(0)),
        instr("number:min_2", "tile_xA", n1=link("tile_x0A.product"), n2=num(IMG_SIZE - 640), minimum=num(0)),
        instr("number:min_2", "tile_yA", n1=link("tile_y0A.product"), n2=num(IMG_SIZE - 640), minimum=num(0)),
        instr("number:add", "roi_cxA", n0=link("tile_xA.minimum"), n1=num(320), sum=num(0)),
        instr("number:add", "roi_cyA", n0=link("tile_yA.minimum"), n1=num(320), sum=num(0)),
    ]
    increment = instr("number:increment", "iter_incA", user_flags=4, value=link("iter.value"),
                        result={"number": 0, "recv": "iter.value"})
    reset = instr("number:set", "iter_resetA", user_flags=4, set=num(0),
                    result={"number": 0, "recv": "iter.value"})
    loop_code = "ve.iter.value < 25"

    if args.demo:
        ws["data"]["children"] = [container("system:while", "while_iter", tile_ops + [roi, increment],
                                              code=loop_code)]
        main_children = [reset, acquire, ws]
    else:
        timer_start = instr("io:timer_start", "timer_startA")
        timer_elapsed = instr("io:timer_elapsed", "timer_elapsedA",
                                timer={"supl": "timer_startA.timer"}, elapsed_ms=num(0))
        body = tile_ops + [
            container("system:if", "if_first_tile", [timer_start, acquire], code="ve.iter.value === 0"),
            ws,
            timer_elapsed,
            script("post", post_js),
            increment,
        ]
        main_children = [reset, container("system:while", "while_iter", body, code=loop_code)]

    variables = {"__valueOrder": ["iter"], "iter": number_var("iter")}

    prog = {
        "engine": {
            "imageSourceMgr": {
                "__valueOrder": ["dirA"],
                "dirA": {
                    "acquired_lines": num(-1), "bytespp": num(4), "create_id": "dir",
                    "current_file": {"string": ""}, "delay_time": num(30),
                    "device": {"string": "n/a"}, "dir": {"string": data_dir + "\\images_color"},
                    "driver": {"string": "n/a"}, "driver_config": {"string": "n/a"},
                    "driver_path": {"string": "n/a"}, "height": num(IMG_SIZE),
                    "name": "dirA", "name_filters": {"string": "*.png *.jpg *.bmp *.tif *.3dr *.crc"},
                    "width": num(IMG_SIZE),
                },
            },
            "variableMgr": variables,
            "program": [{
                "data": {
                    "children": main_children, "enabled": boolean(True), "name": "main",
                    "run_count": num(0), "run_on": num(0), "runs_per_second": num(0),
                    "tab_index": num(0), "time_since_last_call": num(0),
                },
                "id": "system:subroutine", "instr": "main",
            }],
        },
        "info": {"engine build": "x86_64 Jul 29 2026 14:21:41", "engine storage version": 20251124,
                 "engine version": "8.50.01.0712", "os running": "x86_64 Windows 10 Version 2009",
                 "program save time": "30 Nov 2026 22:30:00 +0100"},
        "tabbedMode": False,
        "watchedValues": [],
    }
    out = Path(args.out)
    out.write_text(json.dumps(prog, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{out} generado")


if __name__ == "__main__":
    main()
