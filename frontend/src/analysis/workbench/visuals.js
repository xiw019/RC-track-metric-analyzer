function setup(el) {
  let w = el.clientWidth,
    h = el.clientHeight,
    k = Math.min(2, devicePixelRatio);
  if (el.width !== Math.round(w * k) || el.height !== Math.round(h * k)) {
    el.width = Math.round(w * k);
    el.height = Math.round(h * k);
  }
  const ctx = el.getContext("2d");
  ctx.setTransform(k, 0, 0, k, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}
function text(c, t, x, y, color = "#b9b9b9", size = 12, align = "left") {
  c.fillStyle = color;
  c.font = size + "px Segoe UI, sans-serif";
  c.textAlign = align;
  c.textBaseline = "middle";
  c.fillText(
    settings &&
      typeof t === "string" &&
      !d.cars.some((car) => car.rawName === t)
      ? settings.tr(t)
      : t,
    x,
    y,
  );
}
function line(c, pts, color, width = 1, dash = []) {
  c.beginPath();
  c.setLineDash(dash);
  c.strokeStyle = color;
  c.lineWidth = width;
  c.lineJoin = "round";
  c.lineCap = "round";
  pts.forEach((p, i) => c[i ? "lineTo" : "moveTo"](...p));
  c.stroke();
  c.setLineDash([]);
}
function dot(c, x, y, r, col, diamond = false) {
  c.save();
  c.translate(x, y);
  c.fillStyle = col;
  c.strokeStyle = "#171717";
  c.lineWidth = 1.6;
  c.beginPath();
  if (diamond) {
    c.rotate(Math.PI / 4);
    c.rect(-r * 0.82, -r * 0.82, r * 1.64, r * 1.64);
  } else c.arc(0, 0, r, 0, Math.PI * 2);
  c.fill();
  c.stroke();
  c.restore();
}

const tint = (s, color) => '<span style="color:' + color + '">' + s + "</span>",
  label = (i) => chip(cols[i]) + c(i).name,
  ident = (i) => chip(co(i)) + who(i),
  pair = () => ident(0) + "　 " + ident(1);
const fit = (w, h, vw, vh, p = 0) => {
  let s = Math.min((w - p * 2) / vw, (h - p * 2) / vh),
    l = (w - vw * s) / 2,
    t = (h - vh * s) / 2;
  return {
    s,
    l,
    t,
    xy: ([x, y]) => [x * s + l, y * s + t],
    rev: (x, y) => [(x - l) / s, (y - t) / s],
  };
};
const world = ([x, y]) => [d.origin[0] + x * d.ppm, d.origin[1] + y * d.ppm],
  unpack = (p) => p.slice(2, 4);
function hasWorld(s) {
  return Number.isFinite(s[2]) && Number.isFinite(s[3]);
}
function trail(ctx, i, f0, f1, xy, color, width, fade = false, cam = false) {
  let prev, old;
  for (let f = Math.max(0, f0); f <= Math.min(d.frames - 1, f1); f++) {
    let s = curr(i, f);
    if (!s || (!cam && !hasWorld(s))) continue;
    let p = xy(cam ? s : unpack(s));
    if (prev && f - old < d.fps * 0.45) {
      ctx.globalAlpha = fade ? 0.08 + (0.92 * (f - f0)) / (f1 - f0) : 1;
      line(
        ctx,
        [prev, p],
        typeof color === "string" ? color : color(s),
        width,
        f - old > 1 ? [3, 5] : [],
      );
    }
    prev = p;
    old = f;
  }
  ctx.globalAlpha = 1;
}
function lapline(ctx, i, j, xy, color, w) {
  let l = laps(i)[j];
  trail(ctx, i, fl(l.start), fl(l.end), xy, color, w);
}
// The reconstructed circuit for the loaded overhead image, if the tile fit
// and track limits allow one. It is computed once per image.
let circuitImage, circuitShape;
function circuit() {
  if (
    !d.bird ||
    !settings?.generateCircuit ||
    !image.naturalWidth ||
    image.getAttribute("src") !== d.bird.image
  )
    return;
  if (circuitImage !== d.bird.image) {
    circuitImage = d.bird.image;
    circuitShape = settings.generateCircuit(d.bird, d.limits, image);
  }
  return circuitShape;
}
function course(id, mode = "compare", run = d) {
  const el = $(id),
    [ctx, w, h] = setup(el),
    track = circuit(),
    xs = run.path.map((p) => p[0]),
    ys = run.path.map((p) => p[1]);
  if (track) {
    // Circuit pixels to metres from the grid origin, as used by the path.
    const left = (track.origin[0] - d.origin[0]) / d.ppm,
      top = (track.origin[1] - d.origin[1]) / d.ppm,
      size = track.pitch / d.ppm;
    xs.push(left, left + track.cols * size);
    ys.push(top, top + track.rows * size);
  }
  const x = Math.min(...xs),
    y = Math.min(...ys),
    vw = Math.max(...xs) - x,
    vh = Math.max(...ys) - y;
  const trans = fit(w, h, vw, vh, Math.min(w, h) * (track ? 0.05 : 0.105)),
    xy = ([u, v]) => trans.xy([u - x, v - y]),
    points = run.path.map(xy);
  el.points = points;
  let lw = clamp(trans.s * 0.58, 16, 62);
  if (track) {
    ctx.save();
    ctx.translate(trans.l, trans.t);
    ctx.scale(trans.s / d.ppm, trans.s / d.ppm);
    ctx.translate(-d.origin[0] - x * d.ppm, -d.origin[1] - y * d.ppm);
    settings.drawCircuit(ctx, track);
    ctx.restore();
  } else {
    line(ctx, points, "#545454", lw + 2);
    line(ctx, points, "#282828", lw);
  }

  line(ctx, points, "#626262", 1, [5, 6]);
  if (mode === "report")
    d.cars.forEach((r, i) => lapline(ctx, i, fst(i), xy, cols[i], 2.1));
  else if (mode === "accel") lapline(ctx, a, fst(a), xy, (s) => s[9], 3.4);
  else
    for (let i of [1, 0]) lapline(ctx, i ? b : a, i ? lb : la, xy, co(i), 2.2);
  for (let j of [0, 67, 133]) {
    let [u, v] = points[j],
      p = points[j + 1],
      ang = Math.atan2(p[1] - v, p[0] - u) + Math.PI / 2;
    ctx.save();
    ctx.translate(u, v);
    ctx.rotate(ang);
    line(
      ctx,
      [
        [-lw * 0.53, 0],
        [lw * 0.53, 0],
      ],
      j ? A : W,
      j ? 1.5 : 3,
    );
    ctx.restore();
  }
  function tag(t, u, v, col) {
    u = clamp(u, 17, w - 17);
    v = clamp(v, 12, h - 12);
    ctx.fillStyle = "#101010e8";
    ctx.fillRect(u - 14, v - 9, 28, 18);
    text(ctx, t, u, v, col, 11, "center");
  }
  if (mode !== "accel")
    for (let t of d.turns) {
      let [u, v] = xy(t.world),
        off = lw * 0.5 + 12,
        ang = Math.atan2(v - h / 2, u - w / 2);
      tag(t.name, u + Math.cos(ang) * off, v + Math.sin(ang) * off, W);
    }
  for (let j of [0, 67, 133]) {
    let [u, v] = points[j];
    tag(
      j === 0 ? "S/F" : j === 67 ? "S2" : "S3",
      u,
      v + (v > h / 2 ? 1 : -1) * (lw * 0.51 + 10),
      j ? A : W,
    );
  }
  if (mode === "compare")
    for (let i of [1, 0]) {
      let p = curr(i ? b : a, loc(i));
      if (p) dot(ctx, ...xy(unpack(p)), 7, co(i), !!i);
    }
}
function overhead(id) {
  if (!image.naturalWidth) return;
  let el = $(id),
    [ctx, w, h] = setup(el),
    iw = image.naturalWidth,
    ih = image.naturalHeight,
    T = fit(w, h, iw, ih),
    xy = (p) => T.xy(world(p));
  el.T = T;
  ctx.drawImage(image, T.l, T.t, iw * T.s, ih * T.s);
  {
    ctx.fillStyle = "#0006";
    ctx.fillRect(0, 0, w, h);
    let j = at(a, frame);
    trail(
      ctx,
      a,
      j < 0 ? Math.max(d.first, frame - 100) : fl(laps(a)[j].start),
      frame,
      xy,
      (p) => p[8],
      3.3,
    );
    d.cars.forEach((r, i) => {
      let s = curr(i);
      if (s && hasWorld(s))
        dot(ctx, ...xy(unpack(s)), i === a ? 6 : 4, cols[i]);
    });
  }
  const pts = finish.map(T.xy);
  line(ctx, pts, "#131313", 5);
  line(ctx, pts, A, 2.7);
}
function cross(ctx, p, col, n) {
  let [x, y] = p;
  ctx.strokeStyle = col;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(x, y, 19, 0, Math.PI * 2);
  ctx.stroke();
  ctx.font = "600 12px Segoe UI";
  let l = ctx.measureText(n).width + 14,
    tx = clamp(x - l / 2, 1, ctx.canvas.clientWidth - l),
    ty = y < 50 ? y + 20 : y - 42;
  ctx.fillStyle = "#101010e8";
  ctx.fillRect(tx, ty, l, 20);
  text(ctx, n, tx + l / 2, ty + 10, col, 12, "center");
}
function camera() {
  let v = videos[0];
  if (v.readyState < 2 || !$("cam")) return;
  const el = $("cam"),
    [ctx, w, h] = setup(el),
    T = fit(w, h, v.videoWidth, v.videoHeight);
  el.T = T;
  ctx.drawImage(v, T.l, T.t, v.videoWidth * T.s, v.videoHeight * T.s);
  d.cars.forEach((r, i) => {
    let s = curr(i);
    if (page === 2)
      trail(ctx, i, frame - fl(0.8), frame, T.xy, cols[i], 3, true, true);
    if (s) cross(ctx, T.xy(s), cols[i], r.rawName);
  });
}
function crop(id, i, f, vi = 0) {
  let v = videos[vi];
  if (!$(id) || v.readyState < 2) return;
  let [ctx, w, h] = setup($(id)),
    s = curr(i, f);
  if (!s) {
    text(ctx, "No observation", w / 2, h / 2, "#aaa", 13, "center");
    return;
  }
  let z = Math.min(
      ((page === 3 ? 510 : page === 4 ? 420 : 280) * d.width) / 1920,
      v.videoWidth,
      (v.videoHeight * w) / h,
    ),
    hh = (z * h) / w,
    left = clamp(s[0] - z / 2, 0, v.videoWidth - z),
    top = clamp(s[1] - hh / 2, 0, v.videoHeight - hh);
  ctx.drawImage(v, left, top, z, hh, 0, 0, w, h);
  {
    let x = ((s[0] - left) * w) / z,
      y = ((s[1] - top) * w) / z,
      r = clamp(((w / z) * 41 * d.width) / 1920, 17, h * 0.32);
    for (let j of [-1, 1])
      for (let k of [-1, 1])
        line(
          ctx,
          [
            [x + j * (r - 9), y + k * r],
            [x + j * r, y + k * r],
            [x + j * r, y + k * (r - 9)],
          ],
          page === 3 ? co(vi) : cols[i],
          2,
        );
  }
}
function paintVideo() {
  camera();
  if (page === 2) d.cars.forEach((r, i) => crop("focus" + i, i, frame));
  if (!d.basic && (page === 3 || page === 4)) {
    crop("focusA", a, loc(0));
    if (page === 3) crop("focusB", b, loc(1), 1);
  }
}
function paceGraph() {
  let [ctx, w, h] = setup($("pacegraph")),
    all = d.cars.flatMap((r) => r.laps.map((l) => l.total)),
    lo = Math.min(...all) - 0.18,
    hi = Math.max(...all) + 0.18,
    len = Math.max(...d.cars.map((r) => r.laps.length)),
    x = (i) => (len === 1 ? w / 2 : 62 + ((w - 123) * i) / (len - 1)),
    y = (t) => h - 34 - ((h - 53) * (t - lo)) / (hi - lo);
  for (let j = 0; j < len; j++) {
    line(
      ctx,
      [
        [x(j), 14],
        [x(j), h - 29],
      ],
      "#424242",
    );
    if (j % Math.ceil((len * 40) / w) === 0)
      text(
        ctx,
        (len > 7 ? "L" : "Lap ") + (j + 1),
        x(j),
        h - 14,
        "#aaa",
        12,
        "center",
      );
  }
  for (let k = 1; k < 4; k++) {
    let v = lo + (k * (hi - lo)) / 4;
    line(
      ctx,
      [
        [20, y(v)],
        [w - 20, y(v)],
      ],
      "#313131",
    );
  }
  d.cars.forEach((r, i) => {
    let pts = r.laps.map((l, j) => [x(j), y(l.total)]);
    line(ctx, pts, cols[i], 2);
    pts.forEach(([u, v], j) => {
      dot(ctx, u, v, 5, cols[i]);
      if (len <= Math.max(4, w / 52) || j === fst(i))
        text(
          ctx,
          num(r.laps[j].total),
          len <= 5 ? u + (j === len - 1 ? 14 : -14) : u,
          len <= 5 ? v : v + (j % 2 === 0 ? -12 : 12),
          cols[i],
          11,
          len > 5 ? "center" : j === len - 1 ? "left" : "right",
        );
    });
  });
}
function meter() {
  let [ctx, w, h] = setup($("meter")),
    r = Math.min(w * 0.4, h * 0.41),
    x = w / 2,
    y = h / 2;
  let samples = c(a)
      .samples.slice(fl(race(0).start), fl(race(0).end))
      .filter((s) => s && s[6] != null && s[7] != null),
    max = Math.max(
      1,
      Math.ceil(Math.max(...samples.map((s) => Math.hypot(s[6], s[7])))),
    );
  for (let j = 1; j <= max; j++) {
    ctx.strokeStyle = "#444";
    ctx.beginPath();
    ctx.arc(x, y, (r * j) / max, 0, Math.PI * 2);
    ctx.stroke();
    text(ctx, j + "g", x + 4, y + (r * j) / max - 7, "#aaa", 10);
  }
  line(
    ctx,
    [
      [x - r, y],
      [x + r, y],
    ],
    "#555",
  );
  line(
    ctx,
    [
      [x, y - r],
      [x, y + r],
    ],
    "#555",
  );
  text(ctx, "Acceleration", x, 10, "#aaa", 11, "center");
  text(ctx, "Braking", x, h - 10, "#aaa", 11, "center");
  const xy = (s) => [x + (r * s[7]) / max, y - (r * s[6]) / max];
  for (let s of samples) {
    ctx.fillStyle = co(0) + "66";
    ctx.fillRect(...xy(s), 2, 2);
  }
  let t = curr(a, loc(0));
  if (t && t[6] != null && t[7] != null) {
    line(ctx, [[x, y], xy(t)], W, 1);
    dot(ctx, ...xy(t), 6, A);
  }
}
