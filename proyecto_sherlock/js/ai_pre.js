// ===== ai_pre.js: prepara cada iteracion (imagen i, tile t) =====
(function () {
  var k = ve.iter.value;
  var i = Math.floor(k / N_TILES), t = k % N_TILES;
  var tx = XS[t % XS.length], ty = XS[Math.floor(t / XS.length)];

  if (t === 0) {                                   // primera iteracion de una imagen nueva (en COLOR)
    var ids = manifestIds();
    ve.fileA.file = DATA_DIR + "\\images_color\\" + ids[i] + ".bmp";
    ve.new_img.value = 1;
    ve.t_img.value = now();
  } else {
    ve.new_img.value = 0;
  }
  ve.rectA.cx = tx + TILE / 2;
  ve.rectA.cy = ty + TILE / 2;
  ve.rectA.w = TILE;
  ve.rectA.h = TILE;
})();
