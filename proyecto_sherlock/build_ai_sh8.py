"""Genera sherlock_ai.sh8: deteccion de tanques con la instruccion AI_detection (modelo Astrocyte .mod).

    script ai_init
    while iter < n_iter                  1 iteracion = (imagen, tile 640x640)
        script ai_pre                    mueve el ROI; cambia de imagen (BMP en color) al empezar cada una
        if new_img > 0 -> acquireA       carga la imagen completa 2560x2560 en color
        workspace_color32A
            rectA (ROI 640x640)
                AI_detectionA            inferencia YOLOX-S (GPU) con oil_detect_v1.mod
        script ai_post                   lee las cajas (center/width/height locales al tile -> +origen);
                                         en el ultimo tile: NMS entre tiles 0.4, IoU, P/R/F1
    script ai_final                      metricas -> sherlock_ai_results.json

Reutiliza helpers de build_sh8.py y js/lib.js (utilidades). Datos: export_data.py --color.

Uso:  python proyecto_sherlock/build_ai_sh8.py [--data-dir C:/sherlock_oil] [--model ruta.mod]
                                                [--max-images N] [--out f.sh8]
"""
import argparse
import json
from pathlib import Path

import build_sh8 as b

HERE = Path(__file__).resolve().parent
JS = HERE / "js"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="C:/sherlock_oil")
    ap.add_argument("--model", default="C:/astrocyte_oil/models/oil_detect_v1.mod")
    ap.add_argument("--max-images", type=int, default=0, help="0 = las 20 de validacion")
    ap.add_argument("--out", default=str(HERE / "sherlock_ai.sh8"))
    args = ap.parse_args()

    lib = (JS / "lib.js").read_text(encoding="utf-8")
    lib = lib.replace("@DATA_DIR@", args.data_dir.replace("/", "\\\\"))
    lib = lib.replace("var MAX_IMAGES = 0;", f"var MAX_IMAGES = {args.max_images};")

    def js(name):
        return lib + "\n" + (JS / f"{name}.js").read_text(encoding="utf-8")

    acquire = b.acquire()
    acquire["data"]["bytespp"] = b.num(4)                       # imagen en color (32 bit)

    detection = b.instr(
        "algorithm:AI_detection", "AI_detectionA",
        model={"string": args.model}, candidate_number_max=b.num(300),
        confidence_threshold=b.num(0.25), overlap_threshold=b.num(0.5),
        mark_found_objects=b.boolean(False),
    )
    ws = b.workspace([b.roi_rect([detection])])
    ws["id"] = "system:imageworkspace_c32"
    ws["instr"] = ws["data"]["name"] = "workspace_color32A"

    body = [
        b.script("pre", js("ai_pre")),
        b.container("system:if", "if_new_img", [acquire], code="ve.new_img.value > 0"),
        ws,
        b.script("post", js("ai_post")),
    ]
    main_children = [
        b.script("init", js("ai_init")),
        b.container("system:while", "while_iter", body, code="ve.iter.value < ve.n_iter.value"),
        b.script("final", js("ai_final")),
    ]

    names = ["iter", "n_iter", "new_img", "t_img"]
    variables = {"__valueOrder": names}
    variables.update({n: b.number_var(n) for n in names})

    prog = {
        "engine": {
            "imageSourceMgr": {
                "__valueOrder": ["fileA"],
                "fileA": {
                    "acquired_lines": b.num(-1), "bytespp": b.num(4), "create_id": "file",
                    "device": {"string": "n/a"}, "driver": {"string": "n/a"},
                    "driver_config": {"string": "n/a"}, "driver_path": {"string": "n/a"},
                    "file": {"string": "C:/ProgramData/Teledyne/Sherlock8x64/images/default.bmp"},
                    "height": b.num(b.IMG_SIZE), "name": "fileA", "width": b.num(b.IMG_SIZE),
                },
            },
            "variableMgr": variables,
            "program": [{
                "data": {
                    "children": main_children, "enabled": b.boolean(True), "name": "main",
                    "run_count": b.num(0), "run_on": b.num(0), "runs_per_second": b.num(0),
                    "tab_index": b.num(0), "time_since_last_call": b.num(0),
                },
                "id": "system:subroutine", "instr": "main",
            }],
        },
        "info": {"engine build": "x86_64 Jul 29 2026 14:21:41", "engine storage version": 20251124,
                 "engine version": "8.50.01.0712", "os running": "x86_64 Windows 10 Version 2009",
                 "program save time": "29 Nov 2026 20:00:00 +0100"},
        "tabbedMode": False,
        "watchedValues": [],
    }
    out = Path(args.out)
    out.write_text(json.dumps(prog, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{out} generado")


if __name__ == "__main__":
    main()
