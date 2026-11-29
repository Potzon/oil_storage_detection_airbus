// ===== ai_init.js: una vez antes del bucle (programa AI_detection) =====
// 1 iteracion = (imagen i, tile t). Las salidas de AI_detection (center, width, height) vienen en
// coordenadas LOCALES al tile (verificado en Sherlock); se suma el origen del tile en ai_post.js.
(function () {
  writeText(F_RUNLOG, "");
  writeText(F_IMGRES, "");
  writeText(fBoxes(0), "");
  var ids = manifestIds();
  if (ids.length === 0) throw new Error("manifest.txt vacio o inexistente en " + DATA_DIR);
  ve.iter.value = 0;
  ve.new_img.value = 0;
  ve.n_iter.value = ids.length * N_TILES;
  ve.t_img.value = 0;
  log("init (AI_detection): " + ids.length + " imagenes x " + N_TILES + " tiles = " + (ids.length * N_TILES) + " iteraciones");
})();
