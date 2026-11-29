// ===== lib.js: configuracion y utilidades compartidas (build_sh8.py lo antepone a cada script) =====
// Los scripts de Sherlock no comparten estado: lo que debe persistir entre iteraciones va en
// variables de Sherlock (iter, n_iter, new_img, t_img) o en ficheros de trabajo (work_*.txt).

var DATA_DIR = "@DATA_DIR@";
var MAX_IMAGES = 0;                     // 0 = las 20 de validacion; N = solo las N primeras

var IMG_SIZE = 2560, TILE = 640, STRIDE = 512;
var NMS_IOU = 0.3, IOU_MATCH = 0.5, MAX_PER_TILE = 500;

// blob detector (area, umbrales y agrupacion de results/blob_detector_refined.json)
// El form_factor de Sherlock NO equivale a la circularidad de OpenCV (en tanques reales: mediana
// 0.65, p95 0.85), asi que se calibra: FF_GRID lista los minimos a probar en la MISMA ejecucion
// (grid search sobre train); build_sh8.py --ff-grid lo sustituye. Con 1 valor = evaluacion final.
var FF_GRID = [0.6];
var BLOB = { minArea: 40, maxArea: 3000,
             thrMin: 10, thrMax: 220, thrStep: 10, minDist: 10, minRepeat: 2 };
var AREA_GRID = [40];                   // areas minimas a probar (Python: 20, 30, 40)
var CFGS = [];                          // producto FF_GRID x AREA_GRID, evaluado en paralelo
for (var ia = 0; ia < AREA_GRID.length; ia++)
  for (var iff = 0; iff < FF_GRID.length; iff++) CFGS.push({ ff: FF_GRID[iff], area: AREA_GRID[ia] });
var FF_MIN = Math.min.apply(null, FF_GRID);
var AREA_MIN = Math.min.apply(null, AREA_GRID);
function cfgName(g) { return "ff" + CFGS[g].ff + "_a" + CFGS[g].area; }
// filtro de densidad (results/density_filter.json)
var DENSITY = { radius: 300, minNeighbors: 2 };

var F_MANIFEST = DATA_DIR + "\\manifest.txt";
var F_CANDS = DATA_DIR + "\\work_cands.txt";
function fBoxes(g) { return DATA_DIR + "\\work_boxes_" + g + ".txt"; }   // una por valor de FF_GRID
var F_IMGRES = DATA_DIR + "\\work_images.txt";
var F_RUNLOG = DATA_DIR + "\\run_log.txt";
var F_RESULTS = DATA_DIR + "\\sherlock_results.json";

function now() { return new Date().getTime(); }
function px(p) { return (p.x !== undefined) ? p.x : p[0]; }
function py(p) { return (p.y !== undefined) ? p.y : p[1]; }

// ---------------------------------------------------------------- ficheros
var M_READ = vs.File.OpenMode.ReadOnly | vs.File.OpenMode.Text;
var M_APPEND = vs.File.OpenMode.Append | vs.File.OpenMode.WriteOnly | vs.File.OpenMode.Text;
var M_WRITE = vs.File.OpenMode.WriteOnly | vs.File.OpenMode.Truncate | vs.File.OpenMode.Text;

function readLines(path) {
  var f = vs.File();
  if (!f.exists(path)) return [];
  if (!f.open(path, M_READ)) throw new Error("No se puede abrir " + path);
  var all = f.readAll(), out = [];
  f.close();
  for (var i = 0; i < all.length; i++) {
    var s = ("" + all[i]).replace(/[\r\n]+$/, "");
    if (s.length > 0) out.push(s);
  }
  return out;
}
function appendText(path, s) {
  var f = vs.File();
  if (!f.open(path, M_APPEND)) throw new Error("No se puede escribir " + path);
  f.write(s);
  f.close();
}
function writeText(path, s) {
  var f = vs.File();
  if (!f.open(path, M_WRITE)) throw new Error("No se puede escribir " + path);
  f.write(s);
  f.close();
}
function log(s) { vs.logger.always("" + s); appendText(F_RUNLOG, s + "\n"); }

function readBoxes(path) {
  var lines = readLines(path), boxes = [];
  for (var i = 0; i < lines.length; i++) {
    var p = lines[i].split(" ");
    boxes.push([parseFloat(p[0]), parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3])]);
  }
  return boxes;
}
function manifestIds() {
  var ids = readLines(F_MANIFEST);
  return (MAX_IMAGES > 0) ? ids.slice(0, MAX_IMAGES) : ids;
}

// ---------------------------------------------------------------- tiling
function tileOrigins(size) {
  var o = [], last = size - TILE;
  for (var v = 0; v < last; v += STRIDE) o.push(v);
  o.push(last);
  return o;
}
var XS = tileOrigins(IMG_SIZE);
var N_TILES = XS.length * XS.length;
var N_THR = Math.floor((BLOB.thrMax - BLOB.thrMin) / BLOB.thrStep) + 1;
var PER_IMAGE = N_TILES * N_THR;        // iteraciones del bucle por imagen

// ---------------------------------------------------------------- geometria
function iou(a, b) {
  var iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  var ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0;
  var inter = iw * ih;
  var union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

// rejilla espacial por centro de caja (celda 128 px >= tamano maximo de caja)
var CELL = 128;
function cellKey(cx, cy) { return Math.floor(cx / CELL) + "_" + Math.floor(cy / CELL); }
function cellNeighbors(grid, cx, cy) {
  var gx = Math.floor(cx / CELL), gy = Math.floor(cy / CELL), out = [];
  for (var dx = -1; dx <= 1; dx++) for (var dy = -1; dy <= 1; dy++) {
    var l = grid[(gx + dx) + "_" + (gy + dy)];
    if (l) for (var i = 0; i < l.length; i++) out.push(l[i]);
  }
  return out;
}
function gridAdd(grid, item, cx, cy) {
  var k = cellKey(cx, cy);
  (grid[k] = grid[k] || []).push(item);
}

// NMS greedy con scores iguales (orden de entrada)
function nms(boxes, thr) {
  var keep = [], grid = {};
  for (var i = 0; i < boxes.length; i++) {
    var b = boxes[i], cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2, ok = true;
    var near = cellNeighbors(grid, cx, cy);
    for (var k = 0; k < near.length; k++) if (iou(b, near[k]) > thr) { ok = false; break; }
    if (ok) { keep.push(b); gridAdd(grid, b, cx, cy); }
  }
  return keep;
}

function filterByDensity(boxes, radius, minNeighbors) {
  var grid = {}, cs = [], out = [], i, r2 = radius * radius;
  var G = radius;                                   // celda = radio
  function key(x, y) { return Math.floor(x / G) + "_" + Math.floor(y / G); }
  for (i = 0; i < boxes.length; i++) {
    var c = [(boxes[i][0] + boxes[i][2]) / 2, (boxes[i][1] + boxes[i][3]) / 2];
    cs.push(c);
    var k = key(c[0], c[1]);
    (grid[k] = grid[k] || []).push(i);
  }
  for (i = 0; i < boxes.length; i++) {
    var gx = Math.floor(cs[i][0] / G), gy = Math.floor(cs[i][1] / G), n = 0;
    for (var dx = -1; dx <= 1 && n < minNeighbors; dx++) for (var dy = -1; dy <= 1 && n < minNeighbors; dy++) {
      var l = grid[(gx + dx) + "_" + (gy + dy)];
      if (!l) continue;
      for (var q = 0; q < l.length; q++) {
        var j = l[q];
        if (j === i) continue;
        var ddx = cs[j][0] - cs[i][0], ddy = cs[j][1] - cs[i][1], d2 = ddx * ddx + ddy * ddy;
        if (d2 > 0 && d2 <= r2 && ++n >= minNeighbors) break;
      }
    }
    if (n >= minNeighbors) out.push(boxes[i]);
  }
  return out;
}

// matching greedy en orden de llegada (como evaluate.match_detections sin scores)
function matchDetections(pred, gt) {
  var grid = {}, used = [], j;
  for (j = 0; j < gt.length; j++) {
    used.push(false);
    gridAdd(grid, j, (gt[j][0] + gt[j][2]) / 2, (gt[j][1] + gt[j][3]) / 2);
  }
  var tp = 0, sumIou = 0;
  for (var i = 0; i < pred.length; i++) {
    var p = pred[i], near = cellNeighbors(grid, (p[0] + p[2]) / 2, (p[1] + p[3]) / 2);
    var best = 0, bj = -1;
    for (var q = 0; q < near.length; q++) {
      j = near[q];
      if (used[j]) continue;
      var v = iou(p, gt[j]);
      if (v > best || (v === best && v > 0 && j < bj)) { best = v; bj = j; }
    }
    if (bj >= 0 && best >= IOU_MATCH) { used[bj] = true; tp++; sumIou += best; }
  }
  return { tp: tp, fp: pred.length - tp, fn: gt.length - tp, sumIou: sumIou };
}

// ---------------------------------------------------------------- emulacion de SimpleBlobDetector
// cands: [{x, y, r}] en orden de umbral creciente; agrupa por distancia de centros < minDist y
// conserva los grupos vistos en >= minRepeat umbrales (mismo criterio que OpenCV).
function clusterBlobs(cands) {
  var cells = {}, clusters = [], cs = BLOB.minDist, i, c;
  for (i = 0; i < cands.length; i++) {
    c = cands[i];
    var gx = Math.floor(c.x / cs), gy = Math.floor(c.y / cs), hit = null;
    for (var dx = -1; dx <= 1 && !hit; dx++) for (var dy = -1; dy <= 1 && !hit; dy++) {
      var lst = cells[(gx + dx) + "_" + (gy + dy)];
      if (!lst) continue;
      for (var k = 0; k < lst.length; k++) {
        var cl = lst[k], ddx = cl.x - c.x, ddy = cl.y - c.y;
        if (ddx * ddx + ddy * ddy < cs * cs) { hit = cl; break; }
      }
    }
    if (hit) {
      hit.sx += c.x; hit.sy += c.y; hit.n++; hit.rs.push(c.r);
      hit.x = hit.sx / hit.n; hit.y = hit.sy / hit.n;
    } else {
      var nc = { x: c.x, y: c.y, sx: c.x, sy: c.y, n: 1, rs: [c.r] };
      clusters.push(nc);
      var key = gx + "_" + gy;
      (cells[key] = cells[key] || []).push(nc);
    }
  }
  var out = [];
  for (i = 0; i < clusters.length && out.length < MAX_PER_TILE; i++) {
    var q = clusters[i];
    if (q.n < BLOB.minRepeat) continue;
    q.rs.sort(function (a, b) { return a - b; });
    out.push({ x: q.x, y: q.y, r: q.rs[Math.floor(q.rs.length / 2)] });
  }
  return out;
}

function num6(v) { return isFinite(v) ? Math.round(v * 1e6) / 1e6 : 0; }
