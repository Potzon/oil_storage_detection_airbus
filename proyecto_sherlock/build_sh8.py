"""Genera sherlock.sh8: pipeline de deteccion de tanques con instrucciones en el programa.

Estructura del programa (subrutina main):

    script init                      reinicia ficheros de trabajo y variables
    while iter < n_iter              1 iteracion = (imagen, tile 640x640, umbral)
        script pre                   mueve el ROI, fija el umbral, cambia de imagen si toca
        if new_img > 0
            acquireA                 carga la imagen completa (2560x2560) desde fileA
        workspace_mono8A
            rectA (ROI 640x640, modify_image = false)
                equalizeA            sustituto global de CLAHE
                thresholdA           barrido de umbrales (SimpleBlobDetector emulado)
                connectivity_binaryA blobs blancos, filtrados por area
        script post                  acumula blobs; al cerrar tile/imagen: cluster, NMS, densidad, IoU
    script final                     P/R/F1 -> sherlock_results.json

Los scripts (js/*.js) se incrustan con js/lib.js delante, porque cada instrumento de script
de Sherlock tiene su propio contexto. Variables entre iteraciones: iter, n_iter, new_img, t_img.

Uso:  python proyecto_sherlock/build_sh8.py [--data-dir C:/sherlock_oil] [--max-images N] [--out f.sh8]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
JS = HERE / "js"
OUT = HERE / "sherlock.sh8"
IMG_SIZE = 2560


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


def acquire():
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="C:/sherlock_oil")
    ap.add_argument("--max-images", type=int, default=0, help="0 = las 20 de validacion")
    ap.add_argument("--out", default=str(OUT), help="fichero .sh8 de salida")
    ap.add_argument("--ff-grid", default="0.8",
                    help="minimos de form_factor a probar, separados por comas (1 valor = evaluacion final)")
    ap.add_argument("--area-grid", default="40",
                    help="areas minimas a probar, separadas por comas (Python: 20,30,40)")
    args = ap.parse_args()

    lib = (JS / "lib.js").read_text(encoding="utf-8")
    lib = lib.replace("@DATA_DIR@", args.data_dir.replace("/", "\\\\"))
    lib = lib.replace("var MAX_IMAGES = 0;", f"var MAX_IMAGES = {args.max_images};")
    ff_values = [float(v) for v in args.ff_grid.split(",")]
    lib = lib.replace("var FF_GRID = [0.6];", "var FF_GRID = [" + ", ".join(str(v) for v in ff_values) + "];")
    area_values = [int(v) for v in args.area_grid.split(",")]
    lib = lib.replace("var AREA_GRID = [40];", "var AREA_GRID = [" + ", ".join(str(v) for v in area_values) + "];")

    def js(name):
        return lib + "\n" + (JS / f"{name}.js").read_text(encoding="utf-8")

    chain = [
        instr("preprocessor:equalize", "equalizeA"),
        instr("preprocessor:threshold", "thresholdA", low=num(0), high=num(255), threshold=num(128)),
        instr("algorithm:connectivity_binary", "connectivity_binaryA",
              detect_black_blobs=boolean(False), connect_8_way=boolean(True),
              min_area=num(min(area_values)), max_area=num(3000), max_returned=num(5000),
              calculate_perimeter=boolean(True), bboxes=boolean(False), labels=boolean(False),
              first_blob_bbox=boolean(False), ellipse_axes=boolean(False),
              feret_bboxes=boolean(False), perimeters=boolean(False)),
    ]
    body = [
        script("pre", js("pre")),
        container("system:if", "if_new_img", [acquire()], code="ve.new_img.value > 0"),
        workspace([roi_rect(chain)]),
        script("post", js("post")),
    ]
    main_children = [
        script("init", js("init")),
        container("system:while", "while_iter", body, code="ve.iter.value < ve.n_iter.value"),
        script("final", js("final")),
    ]

    names = ["iter", "n_iter", "new_img", "t_img"]
    variables = {"__valueOrder": names}
    variables.update({n: number_var(n) for n in names})

    prog = {
        "engine": {
            "imageSourceMgr": {
                "__valueOrder": ["fileA"],
                "fileA": {
                    "acquired_lines": num(-1), "bytespp": num(1), "create_id": "file",
                    "device": {"string": "n/a"}, "driver": {"string": "n/a"},
                    "driver_config": {"string": "n/a"}, "driver_path": {"string": "n/a"},
                    "file": {"string": "C:/ProgramData/Teledyne/Sherlock8x64/images/default.bmp"},
                    "height": num(IMG_SIZE), "name": "fileA", "width": num(IMG_SIZE),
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
                 "program save time": "22 Nov 2026 18:00:21 +0100"},
        "tabbedMode": False,
        "watchedValues": [],
    }
    out = Path(args.out)
    out.write_text(json.dumps(prog, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{out} generado")


if __name__ == "__main__":
    main()
