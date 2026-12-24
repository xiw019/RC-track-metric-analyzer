import { measuredSpeedColor, trendFor } from "../../replay/speedColors.ts";
import { chip } from "./markup.js";
import { clamp, num } from "./measurements.js";

export function createVisuals(desk) {
  const { state, root, env } = desk;
  function setup(el) {
    let w = el.clientWidth,
      h = el.clientHeight,
      k = Math.min(2, env.devicePixelRatio);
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
      state.settings &&
        typeof t === "string" &&
        !state.data.cars.some((car) => car.rawName === t)
        ? state.settings.tr(t)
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

  const tint = (s, color) =>
      '<span style="color:' + color + '">' + s + "</span>",
    label = (i) => chip(desk.cols[i]) + desk.carAt(i).name;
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
  /** @returns {[number, number]} */
  const world = ([x, y]) => [
    state.data.origin[0] + x * state.data.ppm,
    state.data.origin[1] + y * state.data.ppm,
  ];
  function hasWorld(s) {
    return Number.isFinite(s.world?.[0]) && Number.isFinite(s.world?.[1]);
  }
  function trail(ctx, i, f0, f1, xy, color, width, fade = false, cam = false) {
    let prev, old;
    const rows = desk
      .carAt(i)
      .samples.range(Math.max(0, f0), Math.min(state.data.frames, f1 + 1));
    for (const s of rows) {
      if (!cam && !hasWorld(s)) continue;
      const f = s.frame;
      const p = xy(cam ? [s.x, s.y] : s.world);
      if (prev && f - old < state.data.fps * 0.45) {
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
    let l = desk.lapsFor(i)[j];
    trail(ctx, i, desk.frameAt(l.start), desk.frameAt(l.end), xy, color, w);
  }
  // The reconstructed circuit for the loaded overhead image, if the tile fit
  // and track limits allow one. It is computed once per image.
  let circuitImage, circuitShape;
  function circuit() {
    if (
      !state.data.bird ||
      !state.settings?.generateCircuit ||
      !desk.image.naturalWidth ||
      desk.image.getAttribute("src") !== state.data.bird.image
    )
      return;
    if (circuitImage !== state.data.bird.image) {
      circuitImage = state.data.bird.image;
      circuitShape = state.settings.generateCircuit(
        state.data.bird,
        state.data.limits,
        desk.image,
      );
    }
    return circuitShape;
  }
  function course(id, mode = "compare", run = state.data) {
    const el = desk.$(id),
      [ctx, w, h] = setup(el),
      track = circuit();
    if (!w || !h) return;
    if (
      !el.layer ||
      el.layer.width !== el.width ||
      el.layer.height !== el.height ||
      el.track !== track ||
      el.lang !== root.host.lang
    ) {
      const layer = env.document.createElement("canvas");
      layer.width = el.width;
      layer.height = el.height;
      const pen = layer.getContext("2d");
      pen.setTransform(ctx.getTransform());
      el.xy = drawCourse(el, pen, w, h, mode, run, track);
      el.layer = layer;
      el.track = track;
      el.lang = root.host.lang;
    }
    ctx.drawImage(el.layer, 0, 0, w, h);
    if (mode === "compare") {
      for (let i = state.selection.length - 1; i >= 0; i--) {
        const p = desk.currentSample(state.selection[i].car, desk.vf(i));
        if (p && hasWorld(p))
          dot(ctx, ...el.xy(p.world), i === 0 ? 5 : 7, desk.co(i), i === 1);
      }
    } else
      state.data.cars.forEach((_, i) => {
        const s = desk.currentSample(i);
        if (s && hasWorld(s))
          dot(
            ctx,
            ...el.xy(s.world),
            i === state.activeCar ? 6 : 4,
            desk.cols[i],
          );
      });
  }
  function drawCourse(el, ctx, w, h, mode, run, track) {
    const xs = run.path.map((p) => p[0]),
      ys = run.path.map((p) => p[1]);
    if (track) {
      // Circuit pixels to metres from the grid origin, as used by the path.
      const left = (track.origin[0] - state.data.origin[0]) / state.data.ppm,
        top = (track.origin[1] - state.data.origin[1]) / state.data.ppm,
        size = track.pitch / state.data.ppm;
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
      ctx.scale(trans.s / state.data.ppm, trans.s / state.data.ppm);
      ctx.translate(
        -state.data.origin[0] - x * state.data.ppm,
        -state.data.origin[1] - y * state.data.ppm,
      );
      state.settings.drawCircuit(ctx, track);
      ctx.restore();
    } else {
      line(ctx, points, "#545454", lw + 2);
      line(ctx, points, "#282828", lw);
    }

    line(ctx, points, "#626262", 1, [5, 6]);
    if (mode === "report")
      state.data.cars.forEach((r, i) =>
        r.laps.forEach((_, j) =>
          lapline(
            ctx,
            i,
            j,
            xy,
            desk.cols[i],
            j === desk.fastestIndex(i) ? 2.1 : 1,
          ),
        ),
      );
    else if (mode === "accel")
      lapline(
        ctx,
        state.activeCar,
        desk.fastestIndex(state.activeCar),
        xy,
        (s) => trendFor(s).color,
        3.4,
      );
    else
      for (let i = state.selection.length - 1; i >= 0; i--)
        lapline(
          ctx,
          state.selection[i].car,
          state.selection[i].lap,
          xy,
          desk.co(i),
          i === 0 ? 2.5 : 1.7,
        );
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
        j ? desk.A : desk.W,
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
      for (let t of state.data.turns) {
        let [u, v] = xy(t.world),
          off = lw * 0.5 + 12,
          ang = Math.atan2(v - h / 2, u - w / 2);
        tag(t.name, u + Math.cos(ang) * off, v + Math.sin(ang) * off, desk.W);
      }
    for (let j of [0, 67, 133]) {
      let [u, v] = points[j];
      tag(
        j === 0 ? "S/F" : j === 67 ? "S2" : "S3",
        u,
        v + (v > h / 2 ? 1 : -1) * (lw * 0.51 + 10),
        j ? desk.A : desk.W,
      );
    }
    return xy;
  }
  function overhead(id) {
    if (!desk.image.naturalWidth) return;
    let el = desk.$(id),
      [ctx, w, h] = setup(el),
      iw = desk.image.naturalWidth,
      ih = desk.image.naturalHeight,
      T = fit(w, h, iw, ih),
      xy = (p) => T.xy(world(p));
    el.T = T;
    ctx.drawImage(desk.image, T.l, T.t, iw * T.s, ih * T.s);
    {
      ctx.fillStyle = "#0006";
      ctx.fillRect(0, 0, w, h);
      let j = desk.lapIndexAt(state.activeCar, state.frame);
      trail(
        ctx,
        state.activeCar,
        j < 0
          ? Math.max(state.data.first, state.frame - 100)
          : desk.frameAt(desk.lapsFor(state.activeCar)[j].start),
        state.frame,
        xy,
        (s) => measuredSpeedColor(s.speed, state.data.ceiling),
        3.3,
      );
      state.data.cars.forEach((_, i) => {
        let s = desk.currentSample(i);
        if (s && hasWorld(s))
          dot(ctx, ...xy(s.world), i === state.activeCar ? 6 : 4, desk.cols[i]);
      });
    }
    const pts = state.data.finish.map(T.xy);
    line(ctx, pts, "#131313", 5);
    line(ctx, pts, desk.A, 2.7);
  }
  function drawObservation(ctx, s, xy, col, name) {
    if (!state.boxes || !s) return;
    const [x, y, w, h] = s.bbox ?? [s.x - 12, s.y - 12, 24, 24];
    const [u, v] = xy([x, y]),
      [r, bottom] = xy([x + w, y + h]);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#000a";
    ctx.strokeRect(u - 4, v - 4, r - u + 8, bottom - v + 8);
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = col;
    ctx.strokeRect(u - 4, v - 4, r - u + 8, bottom - v + 8);
    if (!name) return;
    ctx.font = "12px Segoe UI";
    const width = ctx.measureText(name).width + 14,
      left = clamp(u - 4, 0, ctx.canvas.clientWidth - width);
    const top = v > 24 ? v - 23 : bottom + 5;
    ctx.fillStyle = "#101010e8";
    ctx.fillRect(left, top, width, 19);
    text(ctx, name, left + width / 2, top + 9, col, 12, "center");
  }
  function videoFrame(id, index, carIndex) {
    const el = desk.$(id),
      v = desk.videos[index];
    if (!el) return;
    if (v.error) {
      const [ctx, w, h] = setup(el);
      text(ctx, "Preview unavailable", w / 2, h / 2, desk.W, 14, "center");
      return;
    }
    if (v.seeking || v.readyState < 2) return;
    const [ctx, w, h] = setup(el);
    if (!w || !h) return;
    const f = clamp(
      Math.round(v.currentTime * state.data.fps),
      state.data.first,
      state.data.last,
    );
    const s = carIndex == null ? null : desk.currentSample(carIndex, f);
    const zoom = s && (state.page !== 3 || state.follow);
    const color = state.page === 3 ? desk.co(index) : desk.cols[carIndex];
    if (zoom) {
      const width = Math.min(
        ((state.page === 3 ? 460 : 280) * state.data.width) / 1920,
        state.data.width,
        (state.data.height * w) / h,
      );
      const height = (width * h) / w;
      const x = clamp(s.x - width / 2, 0, state.data.width - width),
        y = clamp(s.y - height / 2, 0, state.data.height - height);
      const sx = v.videoWidth / state.data.width,
        sy = v.videoHeight / state.data.height;
      ctx.drawImage(v, x * sx, y * sy, width * sx, height * sy, 0, 0, w, h);
      drawObservation(
        ctx,
        s,
        ([u, v]) => [((u - x) * w) / width, ((v - y) * h) / height],
        color,
      );
    } else {
      const T = fit(w, h, state.data.width, state.data.height);
      ctx.drawImage(
        v,
        T.l,
        T.t,
        state.data.width * T.s,
        state.data.height * T.s,
      );
      if (carIndex == null)
        state.data.cars.forEach((car, i) => {
          trail(
            ctx,
            i,
            f - desk.frameAt(0.8),
            f,
            T.xy,
            desk.cols[i],
            2,
            true,
            true,
          );
          drawObservation(
            ctx,
            desk.currentSample(i, f),
            T.xy,
            desk.cols[i],
            car.rawName,
          );
        });
      else drawObservation(ctx, s, T.xy, color);
    }
    if (state.page === 3)
      desk.put(
        "r" + id,
        (s
          ? num(desk.speed(s.speed), 1) + " " + state.unit
          : state.settings.tr("No observation")) +
          " · " +
          desk.frameTime(f) +
          " s",
      );
  }
  function paintVideo() {
    if (state.page === 3) {
      videoFrame("focusA", 0, state.selection[0].car);
      if (state.selection.length > 1)
        videoFrame("focusB", 1, state.selection[1].car);
    } else {
      videoFrame("cam", 0);
      if (state.page === 2)
        state.data.cars.forEach((_, i) => videoFrame("focus" + i, 0, i));
    }
  }
  function paceGraph() {
    let [ctx, w, h] = setup(desk.$("pacegraph")),
      all = state.data.cars.flatMap((r) => r.laps.map((l) => l.total)),
      lo = Math.min(...all) - 0.18,
      hi = Math.max(...all) + 0.18,
      len = Math.max(...state.data.cars.map((r) => r.laps.length)),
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
    state.data.cars.forEach((r, i) => {
      let pts = r.laps.map((l, j) => [x(j), y(l.total)]);
      line(ctx, pts, desk.cols[i], 2);
      pts.forEach(([u, v], j) => {
        dot(ctx, u, v, 5, desk.cols[i]);
        if (len <= Math.max(4, w / 52) || j === desk.fastestIndex(i))
          text(
            ctx,
            num(r.laps[j].total),
            len <= 5 ? u + (j === len - 1 ? 14 : -14) : u,
            len <= 5 ? v : v + (j % 2 === 0 ? -12 : 12),
            desk.cols[i],
            11,
            len > 5 ? "center" : j === len - 1 ? "left" : "right",
          );
      });
    });
  }
  // +1 when a positive sideways G is a right turn as seen in the video, -1 when
  // the floor calibration is mirrored. Checked once per car against image headings.
  function turnSign(i) {
    const car = desk.carAt(i);
    if (car.turnSign) return car.turnSign;
    const n = Math.max(2, Math.round(state.data.fps * 0.12));
    const { observed, atFrame, contiguous } = car.samples;
    // Keep the stride anchored to the camera clock across gaps and clip starts.
    const start = contiguous ? n + ((3 - (observed[0].frame % 3)) % 3) : 0;
    let vote = 0;
    for (let j = start; j < observed.length; j += contiguous ? 3 : 1) {
      const m = observed[j];
      if (!contiguous && (m.frame - n) % 3) continue;
      if (m.g_lat == null || Math.abs(m.g_lat) < 0.5) continue;
      const p = contiguous ? observed[j - n] : atFrame(m.frame - n);
      const q = contiguous ? observed[j + n] : atFrame(m.frame + n);
      if (!p || !q) continue;
      const turn = (m.x - p.x) * (q.y - m.y) - (m.y - p.y) * (q.x - m.x);
      if (turn) vote += Math.sign(turn) === Math.sign(m.g_lat) ? 1 : -1;
    }
    return (car.turnSign = vote < 0 ? -1 : 1);
  }
  function hasG(s) {
    return s?.g_long != null && s.g_lat != null;
  }
  // Where a reading sits on a G circle, as the driver would feel it: pushed right
  // in a left turn, forward (up) under braking and back (down) when accelerating.
  function feltG(s, sign, x, y, scale) {
    return [x - scale * sign * s.g_lat, y + scale * s.g_long];
  }
  // Live G circle for the selected car: the current reading and a short trail.
  function liveG() {
    const el = desk.$("liveG");
    if (!el) return;
    const [ctx, w, h] = setup(el);
    const sign = turnSign(state.activeCar),
      r = Math.min(w, h) / 2 - 14,
      x = w / 2,
      y = h / 2;
    if (!desk.carAt(state.activeCar).gScale) {
      const peak = desk
        .carAt(state.activeCar)
        .samples.observed.reduce(
          (m, s) => (hasG(s) ? Math.max(m, Math.hypot(s.g_long, s.g_lat)) : m),
          1,
        );
      desk.carAt(state.activeCar).gScale = Math.ceil(peak);
    }
    const max = desk.carAt(state.activeCar).gScale;
    for (let j = 1; j <= max; j++) {
      ctx.strokeStyle = j === max ? "#4a4a4a" : "#363636";
      ctx.beginPath();
      ctx.arc(x, y, (r * j) / max, 0, Math.PI * 2);
      ctx.stroke();
      text(ctx, j + "g", x + 3, y - (r * j) / max + 11, "#777", 9);
    }
    line(
      ctx,
      [
        [x - r, y],
        [x + r, y],
      ],
      "#3c3c3c",
    );
    line(
      ctx,
      [
        [x, y - r],
        [x, y + r],
      ],
      "#3c3c3c",
    );
    text(ctx, "L", x - r - 10, y + 4, "#888", 10);
    text(ctx, "R", x + r + 3, y + 4, "#888", 10);
    const xy = (s) => feltG(s, sign, x, y, r / max);
    const trail = [];
    for (const s of desk
      .carAt(state.activeCar)
      .samples.range(
        state.frame - Math.round(state.data.fps * 0.6),
        state.frame + 1,
      )) {
      if (hasG(s)) trail.push(xy(s));
    }
    if (trail.length > 1)
      line(ctx, trail, desk.cols[state.activeCar] + "88", 2);
    const now = desk.currentSample(state.activeCar);
    if (hasG(now)) {
      dot(ctx, ...xy(now), 6, desk.cols[state.activeCar]);
      const lat = now.g_lat * sign;
      desk.put("gLat", num(Math.abs(lat), 2) + " g");
      desk.put(
        "gTurn",
        Math.abs(lat) < 0.15
          ? "Straight"
          : lat > 0
            ? "Right turn"
            : "Left turn",
      );
      desk.put("gLong", num(Math.abs(now.g_long), 2) + " g");
      desk.put(
        "gPhase",
        Math.abs(now.g_long) < 0.15
          ? "Steady"
          : now.g_long > 0
            ? "Accelerating"
            : "Braking",
      );
    } else {
      for (const id of ["gLat", "gLong"]) desk.put(id, "—");
      for (const id of ["gTurn", "gPhase"]) desk.put(id, "No reading");
    }
  }
  function meter() {
    const el = desk.$("meter");
    let [ctx, w, h] = setup(el),
      r = Math.min(w * 0.4, h * 0.41),
      x = w / 2,
      y = h / 2;
    if (!el.samples) {
      el.samples = [];
      for (const s of desk
        .selectedCar(0)
        .samples.range(
          desk.frameAt(desk.selectedLap(0).start),
          desk.frameAt(desk.selectedLap(0).end),
        )) {
        if (hasG(s)) el.samples.push(s);
      }
      el.peak = el.samples.reduce(
        (m, s) => Math.max(m, Math.ceil(Math.hypot(s.g_long, s.g_lat))),
        1,
      );
    }
    const samples = el.samples,
      max = el.peak;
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
    text(ctx, "Braking", x, 10, "#aaa", 11, "center");
    text(ctx, "Acceleration", x, h - 10, "#aaa", 11, "center");
    text(ctx, "L", x - r - 12, y + 4, "#aaa", 11);
    text(ctx, "R", x + r + 5, y + 4, "#aaa", 11);
    const sign = turnSign(state.selection[0].car),
      xy = (s) => feltG(s, sign, x, y, r / max);
    for (let s of samples) {
      ctx.fillStyle = desk.co(0);
      ctx.globalAlpha = 0.4;
      ctx.fillRect(...xy(s), 2, 2);
    }
    ctx.globalAlpha = 1;
    let t = desk.currentSample(state.selection[0].car, desk.loc(0));
    if (hasG(t)) {
      line(ctx, [[x, y], xy(t)], desk.W, 1);
      dot(ctx, ...xy(t), 6, desk.A);
    }
  }

  return {
    setup,
    text,
    line,
    dot,
    tint,
    label,
    course,
    overhead,
    paintVideo,
    paceGraph,
    turnSign,
    liveG,
    meter,
  };
}
