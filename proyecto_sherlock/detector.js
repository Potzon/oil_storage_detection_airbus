// Deteccion de tanques de petroleo (Airbus) en Sherlock 8 -- JavaScript embebido (ES5).
// Port del proyecto Python: mismo protocolo de evaluacion (tiles 640/512, NMS, IoU>=0.5,
// matching greedy, P/R/F1) sobre las 20 imagenes de validacion.
//
// Este fichero es la FUENTE: build_sh8.py lo incrusta en sherlock.sh8 sustituyendo @DATA_DIR@.
// Datos de entrada generados por export_data.py (manifest.txt, images/*.bmp, gt/*.txt).
//
// Diferencias inevitables respecto a OpenCV (ver README_sherlock.md):
//  - CLAHE no existe en Sherlock -> se usa equalize (global) por tile.
//  - SimpleBlobDetector se emula: barrido de umbrales + connectivity_binary + filtro de
//    area/circularidad (form_factor) + agrupacion entre umbrales (minRepeatability = 2).
//    No hay filtro de convexidad.

var DATA_DIR = "@DATA_DIR@";           // carpeta ASCII con los datos exportados
var MAX_IMAGES = 0;                    // 0 = todas; N = solo las N primeras (para probar rapido)
var METHODS = ["blob", "blob_density", "hough_tiled"];   // metodos a evaluar

var TILE = 640, STRIDE = 512, NMS_IOU = 0.3, MAX_PER_TILE = 500;
var IOU_MATCH = 0.5;

// --- blob (config ganadora de results/blob_detector_refined.json) ---
var BLOB = {
  minArea: 40, maxArea: 3000,
  minFormFactor: 0.8,                  // equivale a min_circularity (ajustable al validar)
  thrMin: 10, thrMax: 220, thrStep: 10,
  minDistBetweenBlobs: 10, minRepeatability: 2
};
// --- filtro de densidad (results/density_filter.json) ---
var DENSITY = { radius: 300, minNeighbors: 2 };
// --- Hough tileado (results/classic_experiments.json; param1/param2 de OpenCV no tienen
//     equivalente directo en Sherlock: se usan min_radius/max_radius/min_distance) ---
var HOUGH = { minRadius: 4, maxRadius: 60, minDistance: 4, filterSize: 5, maxCircles: 500 };

// ---------------------------------------------------------------- utilidades
function log(s) { vs.logger.always("" + s); }
function px(p) { return (p.x !== undefined) ? p.x : p[0]; }
function py(p) { return (p.y !== undefined) ? p.y : p[1]; }
function now() { return new Date().getTime(); }

function readLines(path) {
  var f = vs.File();
  if (!f.open(path, vs.File.OpenMode.ReadOnly | vs.File.OpenMode.Text))
    throw new Error("No se puede abrir " + path);
  var all = f.readAll();
  f.close();
  var out = [];
  for (var i = 0; i < all.length; i++) {
    var s = ("" + all[i]).replace(/[\r\n]+$/, "");
    if (s.length > 0) out.push(s);
  }
  return out;
}

function readBoxes(path) {
  var lines = readLines(path), boxes = [];
  for (var i = 0; i < lines.length; i++) {
    var p = lines[i].split(" ");
    boxes.push([parseFloat(p[0]), parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3])]);
  }
  return boxes;
}

function tileOrigins(size) {
  var o = [], last = size - TILE;
  for (var v = 0; v < last; v += STRIDE) o.push(v);
  o.push(last);
  return o;
}

// ---------------------------------------------------------------- geometria / evaluacion
function iou(a, b) {
  var ix1 = Math.max(a[0], b[0]), iy1 = Math.max(a[1], b[1]);
  var ix2 = Math.min(a[2], b[2]), iy2 = Math.min(a[3], b[3]);
  var iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1);
  var inter = iw * ih;
  var union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

// NMS greedy con scores iguales: se respeta el orden de entrada
function nms(boxes, thr) {
  var keep = [];
  for (var i = 0; i < boxes.length; i++) {
    var ok = true;
    for (var k = 0; k < keep.length; k++) {
      var a = boxes[i], b = keep[k];
      if (a[0] >= b[2] || b[0] >= a[2] || a[1] >= b[3] || b[1] >= a[3]) continue;
      if (iou(a, b) > thr) { ok = false; break; }
    }
    if (ok) keep.push(boxes[i]);
  }
  return keep;
}

function filterByDensity(boxes, radius, minNeighbors) {
  var cx = [], cy = [], out = [], r2 = radius * radius, i, j;
  for (i = 0; i < boxes.length; i++) {
    cx.push((boxes[i][0] + boxes[i][2]) / 2);
    cy.push((boxes[i][1] + boxes[i][3]) / 2);
  }
  for (i = 0; i < boxes.length; i++) {
    var n = 0;
    for (j = 0; j < boxes.length; j++) {
      if (j === i) continue;
      var dx = cx[j] - cx[i], dy = cy[j] - cy[i];
      var d2 = dx * dx + dy * dy;
      if (d2 > 0 && d2 <= r2 && ++n >= minNeighbors) break;
    }
    if (n >= minNeighbors) out.push(boxes[i]);
  }
  return out;
}

// matching greedy en orden de llegada (igual que evaluate.match_detections sin scores)
function matchDetections(pred, gt) {
  var used = [], j;
  for (j = 0; j < gt.length; j++) used.push(false);
  var tp = 0, sumIou = 0;
  for (var i = 0; i < pred.length; i++) {
    var best = 0, bj = -1;
    for (j = 0; j < gt.length; j++) {
      if (used[j]) continue;
      var v = iou(pred[i], gt[j]);
      if (v > best) { best = v; bj = j; }
    }
    if (bj >= 0 && best >= IOU_MATCH) { used[bj] = true; tp++; sumIou += best; }
  }
  return { tp: tp, fp: pred.length - tp, fn: gt.length - tp, sumIou: sumIou };
}

// ---------------------------------------------------------------- detectores (por tile)
// Cada uno recibe (img, roi, tx, ty) y devuelve cajas en coordenadas de la imagen completa.

function loadTile(roi, img, tx, ty) {
  roi.setPosition(vt.Point(tx + TILE / 2, ty + TILE / 2), TILE, TILE, 0);
  roi.copyFromImage(img, vt.InterpolateNearest);
}

function blobTile(img, roi, tx, ty) {
  var cells = {}, clusters = [], cs = BLOB.minDistBetweenBlobs;
  for (var thr = BLOB.thrMin; thr <= BLOB.thrMax; thr += BLOB.thrStep) {
    loadTile(roi, img, tx, ty);
    vp.pm.preprocessor.equalize({ context: [roi.image] });
    vp.pm.preprocessor.threshold({ context: [roi.image], low: 0, high: 255, threshold: thr });
    var r = vp.pm.algorithm.connectivity_binary({
      context: [roi.image], detect_black_blobs: false, connect_8_way: true,
      min_area: BLOB.minArea, max_area: BLOB.maxArea, max_returned: 5000,
      calculate_perimeter: true
    });
    var n = r.count;
    for (var i = 0; i < n; i++) {
      if (r.form_factor[i] < BLOB.minFormFactor) continue;
      var x = px(r.centroid[i]), y = py(r.centroid[i]);
      var rad = Math.sqrt(r.area[i] / Math.PI);
      // agrupa blobs de umbrales distintos cuyo centro dista < minDistBetweenBlobs
      var gx = Math.floor(x / cs), gy = Math.floor(y / cs), hit = null;
      for (var dx = -1; dx <= 1 && !hit; dx++) for (var dy = -1; dy <= 1 && !hit; dy++) {
        var lst = cells[(gx + dx) + "_" + (gy + dy)];
        if (!lst) continue;
        for (var k = 0; k < lst.length; k++) {
          var c = lst[k], ddx = c.x - x, ddy = c.y - y;
          if (ddx * ddx + ddy * ddy < cs * cs && c.lastThr !== thr) { hit = c; break; }
        }
      }
      if (hit) {
        hit.sx += x; hit.sy += y; hit.n++; hit.rs.push(rad); hit.lastThr = thr;
        hit.x = hit.sx / hit.n; hit.y = hit.sy / hit.n;
      } else {
        var nc = { x: x, y: y, sx: x, sy: y, n: 1, rs: [rad], lastThr: thr };
        clusters.push(nc);
        var key = gx + "_" + gy;
        (cells[key] = cells[key] || []).push(nc);
      }
    }
  }
  var boxes = [];
  for (var q = 0; q < clusters.length && boxes.length < MAX_PER_TILE; q++) {
    var cl = clusters[q];
    if (cl.n < BLOB.minRepeatability) continue;
    cl.rs.sort(function (a, b) { return a - b; });
    var rr = cl.rs[Math.floor(cl.rs.length / 2)];
    boxes.push([cl.x - rr + tx, cl.y - rr + ty, cl.x + rr + tx, cl.y + rr + ty]);
  }
  return boxes;
}

function houghTile(img, roi, tx, ty) {
  loadTile(roi, img, tx, ty);
  vp.pm.preprocessor.equalize({ context: [roi.image] });
  vp.pm.preprocessor.median({ context: [roi.image] });
  var h = vp.pm.algorithm.hough_circle({
    context: [roi.image], filter_size: HOUGH.filterSize,
    min_radius: HOUGH.minRadius, max_radius: HOUGH.maxRadius,
    min_distance: HOUGH.minDistance, max_circles: HOUGH.maxCircles, draw_circles: 0
  });
  var boxes = [];
  for (var i = 0; i < h.circle_count && i < MAX_PER_TILE; i++) {
    var x = px(h.circle_centers[i]), y = py(h.circle_centers[i]), rr = h.circle_radii[i];
    boxes.push([x - rr + tx, y - rr + ty, x + rr + tx, y + rr + ty]);
  }
  return boxes;
}

function detectTiled(img, tileFn) {
  var roi = vt.RoiRect(), all = [];
  var xs = tileOrigins(img.width), ys = tileOrigins(img.height);
  for (var a = 0; a < ys.length; a++)
    for (var b = 0; b < xs.length; b++) {
      var tb = tileFn(img, roi, xs[b], ys[a]);
      for (var i = 0; i < tb.length; i++) all.push(tb[i]);
    }
  return nms(all, NMS_IOU);
}

// ---------------------------------------------------------------- salida
function num(v) { return (isFinite(v) ? Math.round(v * 1e6) / 1e6 : 0); }

function writeResults(path, results) {
  var f = vs.File();
  if (!f.open(path, vs.File.OpenMode.WriteOnly | vs.File.OpenMode.Truncate | vs.File.OpenMode.Text))
    throw new Error("No se puede escribir " + path);
  var parts = [];
  for (var m in results) {
    var r = results[m];
    parts.push('  "' + m + '": {"precision": ' + num(r.precision) + ', "recall": ' + num(r.recall) +
      ', "f1": ' + num(r.f1) + ', "mean_iou_matched": ' + num(r.meanIou) + ', "tp": ' + r.tp +
      ', "fp": ' + r.fp + ', "fn": ' + r.fn + ', "mean_inference_time_s": ' + num(r.meanTime) +
      ', "images": ' + r.images + '}');
  }
  f.write("{\n" + parts.join(",\n") + "\n}\n");
  f.close();
}

// ---------------------------------------------------------------- main
(function main() {
  var ids = readLines(DATA_DIR + "\\manifest.txt");
  if (MAX_IMAGES > 0) ids = ids.slice(0, MAX_IMAGES);
  log("sherlock oil-tank: " + ids.length + " imagenes, metodos=" + METHODS.join(","));

  var acc = {}, mi;
  for (mi = 0; mi < METHODS.length; mi++)
    acc[METHODS[mi]] = { tp: 0, fp: 0, fn: 0, sumIou: 0, time: 0, images: 0 };

  for (var n = 0; n < ids.length; n++) {
    var img = vt.Image();
    if (!img.load(DATA_DIR + "\\images\\" + ids[n] + ".bmp"))
      throw new Error("No se puede cargar la imagen " + ids[n]);
    var gt = readBoxes(DATA_DIR + "\\gt\\" + ids[n] + ".txt");

    var blobBoxes = null, blobTime = 0;
    for (mi = 0; mi < METHODS.length; mi++) {
      var m = METHODS[mi], pred, t1 = now();
      if (m === "blob" || m === "blob_density") {
        if (blobBoxes === null) { blobBoxes = detectTiled(img, blobTile); blobTime = now() - t1; }
        var t2 = now();
        pred = (m === "blob") ? blobBoxes : filterByDensity(blobBoxes, DENSITY.radius, DENSITY.minNeighbors);
        // el tiempo de blob_density incluye el del blob detector previo
        acc[m].time += (blobTime + (m === "blob" ? 0 : now() - t2)) / 1000;
      } else if (m === "hough_tiled") {
        pred = detectTiled(img, houghTile);
        acc[m].time += (now() - t1) / 1000;
      } else {
        throw new Error("metodo desconocido: " + m);
      }
      var r = matchDetections(pred, gt), a = acc[m];
      a.tp += r.tp; a.fp += r.fp; a.fn += r.fn; a.sumIou += r.sumIou; a.images++;
      log("[" + (n + 1) + "/" + ids.length + "] " + ids[n].substr(0, 8) + " " + m +
          " pred=" + pred.length + " gt=" + gt.length + " tp=" + r.tp);
    }
  }

  var results = {};
  for (mi = 0; mi < METHODS.length; mi++) {
    var k = METHODS[mi], s = acc[k];
    var p = (s.tp + s.fp) > 0 ? s.tp / (s.tp + s.fp) : 0;
    var rc = (s.tp + s.fn) > 0 ? s.tp / (s.tp + s.fn) : 0;
    results[k] = {
      precision: p, recall: rc, f1: (p + rc) > 0 ? 2 * p * rc / (p + rc) : 0,
      meanIou: s.tp > 0 ? s.sumIou / s.tp : 0, tp: s.tp, fp: s.fp, fn: s.fn,
      meanTime: s.images > 0 ? s.time / s.images : 0, images: s.images
    };
    log("== " + k + " P=" + num(p) + " R=" + num(rc) + " F1=" + num(results[k].f1) +
        " IoU=" + num(results[k].meanIou) + " t/img=" + num(results[k].meanTime) + "s");
  }
  writeResults(DATA_DIR + "\\sherlock_results.json", results);
  log("Resultados en " + DATA_DIR + "\\sherlock_results.json");
})();
