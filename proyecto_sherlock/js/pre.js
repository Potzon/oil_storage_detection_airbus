// ===== pre.js: prepara cada iteracion (imagen i, tile t, umbral h) =====
(function () {
  var k = ve.iter.value;
  var i = Math.floor(k / PER_IMAGE), r = k % PER_IMAGE;
  var t = Math.floor(r / N_THR), h = r % N_THR;
  var tx = XS[t % XS.length], ty = XS[Math.floor(t / XS.length)];

  if (r === 0) {                                   // primera iteracion de una imagen nueva
    var ids = manifestIds();
    ve.fileA.file = DATA_DIR + "\\images\\" + ids[i] + ".bmp";
    ve.new_img.value = 1;
    ve.t_img.value = now();
  } else {
    ve.new_img.value = 0;
  }
  ve.rectA.cx = tx + TILE / 2;
  ve.rectA.cy = ty + TILE / 2;
  ve.rectA.w = TILE;
  ve.rectA.h = TILE;
  ve.thresholdA.threshold = BLOB.thrMin + h * BLOB.thrStep;
})();
