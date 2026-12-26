import assert from "node:assert/strict";
import test from "node:test";
import { createReport } from "../src/analysis/workbench/report.ts";
import { renderToStaticMarkup } from "react-dom/server";
import "./tsx.mjs";

const { default: ReportView } = await import("../src/analysis/workbench/ReportView.tsx");

function editorButton(node, text, scope) {
  if (Array.isArray(node)) return node.flatMap((child) => editorButton(child, text, scope));
  if (!node?.props) return [];
  if (node.props.id === scope) scope = undefined;
  if (!scope && node.type === "button" && node.props.children === text) return [node.props.onClick];
  if (typeof node.type === "function") return editorButton(node.type(node.props), text, scope);
  return editorButton(node.props.children, text, scope);
}
import * as selection from "../src/analysis/workbench/selection.ts";
import * as alignment from "../src/analysis/workbench/alignment.ts";
import { recordingSession } from "../src/analysis/workbench/session.ts";

// Exercise the production controller with a small DOM and a controllable clock.
// Layout and media decoding are checked in the browser.
function desk(input) {
  const canvas = () => {
    const ctx = new Proxy({}, { get: (obj, k) => obj[k] ?? (() => {}) });
    return { clientWidth: 500, clientHeight: 360, getContext: () => ctx };
  };
  let languageChanges = 0;
  const events = [],
    calls = [],
    nodes = new Map();
  const context = {
    paints: [],
    devicePixelRatio: 1,
    Image: class { removeAttribute() {} },
    window: new EventTarget(),
    getComputedStyle: () => ({ getPropertyValue: () => "#aaaaaa" }),
    cancelAnimationFrame() {},
    document: {
      createElement(tag) {
        if (tag === "canvas") return canvas();
        if (tag === "video") return {
          removeAttribute(name) { delete this[name]; },
          load() {},
          remove() {},
        };
        throw new Error("Unexpected element " + tag);
      },
      host: {},
      appendChild() {},
      querySelector() { return null; },
      getElementById(id) {
        return nodes.get(id) ?? null;
      },
    },
  };
  const library = [{ id: "test", name: "Demo" }, { id: "next", name: "Other" }];
  const ui = createReport(context.document, {
    data: input,
    choose: (id) => calls.push(id),
    onActivities: () => events.push("home"),
    exit: (mode, frame) => events.push([mode, frame]),
    display: {
      remember() {},
      tr: (x) => x,
      toggleLanguage: () => languageChanges++,
      setUnit() {},
      unit: "mph",
    },
  }, () => {}, context);
  ui.repaint = ui.paint;
  ui.paint = () => context.paints.push(ui.state.page === 3 ? ui.state.q : ui.state.frame);
  const view = () => ReportView({ desk: ui, library });
  const html = () => renderToStaticMarkup(view());
  nodes.set("main", { get innerHTML() { return html().split("<main")[1].split("</main>")[0]; } });
  nodes.set("ctx", { get innerHTML() { return html().split("</header>")[1].split("<main")[0]; } });
  if (!input.basic) {
    ui.toggleLap(0, 0);
    ui.toggleLap(1, 0);
  }
  nodes.set("chart", canvas());
  return {
    ui,
    events,
    calls,
    nodes,
    context,
    languageChanges: () => languageChanges,
    view,
  };
}
// The metrics read of the server for the same recording.
function metricsOf(data) {
  const { cars } = data;
  const id = (car) => [data.key, data.revision, car.id].join("/");
  const rows = cars.map((car) => ({
    ...Object.fromEntries(summaryFields.map((name) => [name, null])),
    laps: car.laps.length, best: 3.5, peak_speed: 32.18688, observed: 0.9,
    id: id(car), label: car.name, vehicle_id: id(car), vehicle: null, review: false, on_track: null,
  }));
  return {
    source: data.key, open: false, finish: { placed: true, default: false }, lap_length: 20, cars: rows,
    vehicles: rows.map((car) => ({ ...car, cars: [car.id] })),
    laps: cars.flatMap((car) => car.laps.map((lap) => ({
      id: id(car) + "/" + lap.n, car: id(car), number: lap.n, duration: lap.total, start: lap.start,
      estimated: lap.est, missed: lap.miss, sectors: null,
    }))),
  };
}
const summaryFields = ["last", "average", "consistency", "ideal", "average_speed", "distance", "peak_g"];
const video = {
  id: "test",
  name: "Test",
  fps: 10,
  frames: 1500,
  duration: 150,
  width: 640,
};
function fixture() {
  const profile = {
    time: Array.from({ length: 201 }, (_, i) => i / 50),
    speed: Array(201).fill(16.09344),
    sectors: [1, 1, 2],
  };
  const cars = [400, 1300].map((start, i) => ({
    id: 7 + i,
    name: "Car " + i,
    summary: { peak_speed: 17, best: 4, observed: 0.9 },
    laps: [
      {
        lap_number: 1,
        start_frame: start,
        end_frame: start + 40,
        lap_time: 4.00003,
      },
    ],
    samples: [0, 20].map((n) => ({
      frame: start + n,
      observed: n === 0,
      speed: 16.09344,
      g_lat: -1.2,
      x: 6,
      y: 8,
      accel: 2,
    })),
  }));
  return {
    cars,
    start_frame: 0,
    finish: { placed: true, default: false, world: null },
    bird: { finish: [] },
    chrono: {
      length: 20,
      path: Array(201).fill([0, 0]),
      cars: { 7: { laps: { 1: profile } }, 8: { laps: { 1: profile } } },
    },
  };
}

test("G direction uses absolute camera frame steps and the lap excludes its finish", () => {
  const result = fixture();
  result.start_frame = 397;
  const car = result.cars[0];
  car.samples = [397, 400, 402, 404, 405, 406, 439, 440].map((frame) => ({
    frame, observed: frame !== 405, x: frame, y: frame === 406 ? 1 : 0,
    // Encode the frame in the vertical coordinate, keeping the lap under 1g.
    g_lat: frame === 404 ? -0.8 : 0, g_long: frame === 440 ? 20 : (frame - 400) / 100,
  }));
  const { ui, nodes, context } = desk(recordingSession(video, result));
  // At 10 FPS the old stride starts at frame 2 and votes every third frame.
  assert.equal(ui.turnSign(0), -1);
  nodes.set("meter", nodes.get("chart"));
  // Observe the frames drawn on the static layer, including the 1g scale.
  const plotted = [];
  const layer = context.document.createElement("canvas");
  layer.getContext().fillRect = (x, y) => plotted.push([x, y]);
  context.document.createElement = () => layer;
  ui.meter();
  const radius = 360 * 0.41;
  const frames = plotted.map(([, y]) => Math.round(400 + (y - 180) * 100 / radius));
  assert.deepEqual(frames, [400, 402, 404, 406, 439]);
  assert.equal(plotted[2][0], 250 - radius * 0.8);
  ui.state.q = 100;
  ui.meter();
  assert.equal(plotted.length, 5, "moving the cursor does not redraw the lap");
});

test("A dense clip keeps the G sampling phase for every possible start offset", () => {
  for (const start of [396, 397, 398]) {
    const result = fixture();
    result.start_frame = start;
    result.cars[0].samples = Array.from({ length: 20 }, (_, i) => ({
      frame: start + i, observed: true, x: i, y: i * i,
      g_lat: (start + i - 2) % 3 === 0 ? -1 : 1,
    }));
    const { ui } = desk(recordingSession(video, result));
    assert.equal(ui.turnSign(0), -1);
  }
});

test("The speed chart breaks at missing frames and absent speeds", () => {
  const result = fixture();
  result.start_frame = 400;
  result.end_frame = 411;
  result.cars[0].samples = [399, 400, 401, 403, 404, 405, 406, 407, 411, 412].map(
    (frame) => ({ frame, speed: frame === 405 ? null : 1, observed: frame !== 407 }),
  );
  const { ui, nodes } = desk(recordingSession(video, result));
  const ctx = nodes.get("chart").getContext("2d");
  const strokes = [];
  ctx.moveTo = () => strokes.push("start");
  ctx.lineTo = () => strokes.push("join");
  ui.drawTimeline({}, ctx, 500, 360);
  // Ignore the four horizontal grid lines.
  assert.deepEqual(strokes.slice(8), ["start", "join", "start", "join", "start", "start"]);
});

function slowPlayback(result) {
  const { ui, context, nodes } = desk(recordingSession(video, result));
  nodes.set("map", {});
  let next;
  context.performance = { now: () => 0 };
  context.requestAnimationFrame = (callback) => {
    next = callback;
    return 1;
  };
  context.cancelAnimationFrame = () => {
    next = undefined;
  };
  function tick(ms) {
    const callback = next;
    next = undefined;
    callback(ms);
  }
  const controls = ui;
  controls.changeRate(0.25);
  return { ui, context, controls, paints: context.paints, tick, pending: () => !!next };
}

test("Disposing a playing desk cancels its clock, media callbacks and resize listener", () => {
  const { ui, context, controls, paints, pending } = slowPlayback(fixture());
  controls.go(3);
  controls.play();
  assert.ok(pending());
  paints.length = 0;
  context.window.dispatchEvent(new Event("resize"));
  assert.equal(paints.length, 1);
  ui.dispose();
  ui.dispose();
  assert.equal(pending(), false);
  paints.length = 0;
  context.window.dispatchEvent(new Event("resize"));
  assert.deepEqual(paints, []);
  for (const video of ui.videos) {
    assert.equal(video.src, undefined);
    assert.equal(video.onloadeddata, null);
    assert.equal(video.onseeked, null);
    assert.equal(video.onerror, null);
  }
});

test("Quarter speed paints each changed frame once and stops on the last picture", () => {
  const { controls, paints, tick, pending } = slowPlayback(null);
  controls.seek(1497);
  paints.length = 0;
  controls.play();
  for (let ms = 0; ms <= 700 && pending(); ms += 100) tick(ms);
  assert.deepEqual(paints, [1497, 1498, 1499]);
  assert.equal(pending(), false);
  controls.step(-1);
  controls.seek(1498);
  assert.deepEqual(paints.slice(-2), [1498, 1498]);
  controls.play();
  assert.equal(pending(), true);
  controls.play();
  assert.equal(pending(), false);
});

test("Comparison still paints progress between video frames", () => {
  const { controls, paints, tick } = slowPlayback(fixture());
  controls.go(3);
  controls.seek(0);
  paints.length = 0;
  controls.play();
  // At 10 fps both positions round to the same video frame.
  tick(10);
  tick(110);
  assert.equal(paints.length, 2);
  assert.ok(paints[0] > 0 && paints[1] > paints[0]);
});

test("Same lap numbers on different cars preserve frame origin and finish precision", () => {
  const { ui } = desk(recordingSession(video, fixture()));
  assert.equal(ui.loc(0, 0), 400);
  assert.equal(ui.loc(1, 0), 1300);
  assert.equal(ui.elapsed(0, 200), 4.00003);
});
test("Predictions and missing frames never acquire measured telemetry", () => {
  const { ui } = desk(recordingSession(video, fixture()));
  assert.equal(ui.channelAt(0, 0, 4), 10);
  assert.equal(ui.channelAt(0, 0, 7), -1.2);
  assert.equal(ui.channelAt(0, 0, 5), 2);
  for (const x of [50, 100])
    for (const k of [4, 5, 6, 7]) assert.equal(ui.channelAt(0, x, k), null);
});
test("The readout, the traces and the video label share the measured speed of one frame", () => {
  const { ui } = desk(recordingSession(video, fixture()));
  // Resampling over distance smooths the lap trace, so it differs from the frame.
  const sample = ui.currentSample(0, ui.loc(0, 0));
  sample.speed = 21.7;
  assert.equal(ui.channelAt(0, 0, 4), ui.speed(sample.speed));
});
test("A reversed time axis leaves all cars in the workspace", () => {
  const data = fixture();
  data.chrono.cars[7].laps[1].time[10] = 0;
  const { ui, nodes } = desk(recordingSession(video, data));
  assert.equal(ui.state.page, 1);
  assert.match(nodes.get("ctx").innerHTML, /Car 1/);
  ui.go(3);
  assert.equal(ui.state.page, 1);
});
test("Opening another recording never exits into the editor", () => {
  for (const data of [null, fixture(), { ...fixture(), chrono: null }]) {
    const { ui, events, calls, view } = desk(recordingSession(video, data));
    ui.openRow("next");
    assert.deepEqual(calls, ["next"]);
    assert.deepEqual(events, []);
    ui.openRow("test");
    assert.equal(ui.state.page, 1);
    ui.home();
    assert.deepEqual(events, ["home"]);
    // Invoke the actual React handlers to verify the editor destinations.
    for (const name of ["Track setup", "Tracking"]) editorButton(view(), name)[0]();
    assert.deepEqual(events, ["home", ["scale", ui.state.frame], ["select", ui.state.frame]]);
  }
});
test("Leaving comparison pauses once and bookmarks the editor's camera frame", () => {
  const { ui, context, events, nodes } = desk(recordingSession(video, fixture()));
  nodes.set("map", {});
  let stops = 0, bookmark;
  context.cancelAnimationFrame = () => stops++;
  ui.state.settings.remember = (value) => { bookmark = value; };
  ui.go(3);
  ui.seek(100);
  stops = 0;
  ui.leave("review");
  assert.equal(stops, 1);
  assert.equal(bookmark.position, 100);
  assert.equal(bookmark.frame, 420);
  assert.deepEqual(events, [["review", 420]]);
});
test("The focus views label every car with its own speed", () => {
  const { ui, nodes } = desk(recordingSession(video, { ...fixture(), chrono: null }));
  nodes.delete("chart");
  for (const id of ["slider", "rfocus0", "rfocus1"]) nodes.set(id, {});
  ui.seek(400);
  ui.go(2);
  ui.paintTimeline();
  assert.equal(nodes.get("rfocus0").textContent, "10.0 mph");
  assert.equal(nodes.get("rfocus1").textContent, "— mph");
});
test("The metrics panel reads the loaded sample and lap at the playhead", () => {
  const { ui, nodes, context } = desk(recordingSession(video, fixture(), "analysis:alias.setup"));
  for (const id of ["slider", "pacegraph"]) nodes.set(id, nodes.get("chart"));
  ui.setLayer(1);
  nodes.set("bird", nodes.get("chart"));
  let reads = 0;
  const stop = ui.clock.subscribe(() => reads++);
  ui.state.frame = 420;
  ui.repaint();
  const [first, second] = ui.clock.read();
  assert.deepEqual(first, { car: "test/analysis/7", lap: 1, elapsed: 2, speed: undefined, accel: undefined,
    g_long: undefined, g_lat: undefined, g_total: undefined });
  assert.equal(second.lap, null);
  assert.equal(ui.clock.read(), ui.clock.read(), "a reading is stable between paints");
  ui.state.frame = 400;
  ui.repaint();
  assert.deepEqual([ui.clock.read()[0].speed, ui.clock.read()[0].accel, ui.clock.read()[0].g_lat], [16.09344, 2, -1.2]);
  assert.equal(reads, 2);
  stop();
  ui.repaint();
  assert.equal(reads, 2);
});
test("Untracked clips allow replay while comparison and telemetry remain disabled", () => {
  const { ui, nodes } = desk(recordingSession(video, null));
  ui.go(2);
  ui.go(3);
  ui.go(4);
  assert.equal(ui.state.page, 2);
  assert.match(nodes.get("main").innerHTML, /id="cam"/);
  assert.doesNotMatch(nodes.get("main").innerHTML, /id="bird"/);
});
test("The pace graph reads each lap a bounded number of times and keeps the first tied best", () => {
  const data = recordingSession(video, fixture());
  let reads = 0;
  for (const car of data.cars) {
    const [sample] = car.laps;
    car.laps = Array.from({ length: 100 }, (_, i) => ({
      ...sample,
      n: i + 1,
      get total() {
        reads++;
        return i === 17 || i === 21 ? 3.1 : 4 + i / 1000;
      },
    }));
  }
  const { ui, nodes } = desk(data);
  nodes.set("pacegraph", nodes.get("chart"));
  reads = 0;
  ui.paceGraph();
  assert.ok(reads <= 6 * 200, `Read lap times ${reads} times for 200 points`);
  assert.equal(ui.fastestIndex(0), 17);
  assert.equal(ui.fastestIndex(1), 17);
  const ranked = ui.state.laps;
  renderToStaticMarkup(ReportView({ desk: ui, library: [] }));
  assert.equal(ui.state.laps, ranked);
  assert.equal(ranked.rows[0].j, 0, "Sorting the report must not reorder replay laps");
});

test("Incomplete reports explain the missing data and offer the next available editor", () => {
  const { cars } = fixture();
  const points = [[0, 0], [10, 0], [10, 5], [0, 5]];
  const track = { points, finish: [] };
  const timed = { points, finish: [[2, 0], [2, 2]] };
  for (const [lineup, calibration, reason, button, mode] of [
    [[], null, "Choose the track and cars", "Track setup", "scale"],
    [[], track, "Choose the track and cars", "Choose cars", "select"],
    [cars, null, "Calibrate the track", "Track setup", "scale"],
    [cars, track, "Set a finish line", "Place the line", "finish"],
    [[{ ...cars[0], laps: [] }], timed, "No car has a complete lap", "Review tracking", "select"],
    [cars, timed, "incomplete distance data", "Review tracking", "select"],
  ]) {
    const { nodes, view, events, ui } = desk(recordingSession(video, {
      cars: lineup, calibration, start_frame: 0, finish: { placed: calibration === timed, default: false, world: null },
    }));
    assert.ok(nodes.get("main").innerHTML.includes(reason), reason);
    if (!lineup.length) assert.doesNotMatch(nodes.get("main").innerHTML, /<button/);
    assert.ok(nodes.get("ctx").innerHTML.includes(">" + button + "</button>"), button);
    editorButton(view(), button, "ctx")[0]();
    assert.deepEqual(events, [[mode, ui.state.frame]]);
  }
});
test("Lap Analysis lists the braking points of the focus lap against the reference", () => {
  const field = fixture();
  const zone = (start, end) => ({ start, end, at: start / 10, until: end / 10, speed: 20 });
  const brake = (car, braking) => {
    const { laps } = car, [first] = Object.keys(laps);
    return { ...car, laps: { ...laps, [first]: { ...laps[first], braking } } };
  };
  const [a, b] = field.cars.map((car) => car.id);
  field.chrono.cars = {
    [a]: brake(field.chrono.cars[a], [zone(4, 6), zone(12, 13)]),
    [b]: brake(field.chrono.cars[b], [zone(3.2, 5), zone(8, 9)]),
  };
  const { ui, nodes } = desk(recordingSession(video, field));
  ui.go(3);
  const text = () => nodes.get("main").innerHTML.split("Braking points")[1].replace(/<[^>]*>/g, " ").replace(/\s+/g, " ");
  assert.match(text(), /B1 4\.0 m [\d.]+ \S+ 3\.2 m [\d.]+ \S+ 0\.8 m later B2 12\.0 m [\d.]+ \S+ — — —/);
  ui.toggleLap(1, 0);
  assert.doesNotMatch(text(), /later|Reference/);
});
test("A car without a lap or without lap data keeps the map, G and comparison of the others", () => {
  const field = fixture();
  field.cars.push({ ...field.cars[0], id: 21, name: "Lost", laps: [] });
  const { ui, nodes } = desk(recordingSession(video, field));
  ui.go(1);
  assert.match(nodes.get("main").innerHTML, /id="map".*id="liveG"/s);
  ui.clear();
  ui.selectCar(field.cars.length - 1);
  assert.match(nodes.get("main").innerHTML, /id="liveG"/);
  ui.go(3);
  assert.equal(ui.state.page, 3);
  assert.equal(ui.state.selection[0].car, ui.state.laps.order[0]);
});
test("A mapped Run without a complete lap still shows the map and G", () => {
  const field = fixture();
  const { ui, nodes } = desk(recordingSession(video, { ...field, calibration: { points: [[0, 0], [10, 0], [10, 5]] },
    finish: { placed: true, default: true, world: null }, chrono: null, cars: field.cars.map((car) => ({ ...car, laps: [] })) }));
  assert.match(nodes.get("main").innerHTML, /id="map".*id="liveG".*No car has a complete lap/s);
  assert.doesNotMatch(nodes.get("main").innerHTML, /pacegraph/);
  ui.go(2);
  assert.match(nodes.get("main").innerHTML, /id="focus0"/);
});
test("full and partial reports return to Runs without archive controls", () => {
  for (const result of [fixture(), { ...fixture(), chrono: null }]) {
    const { ui, nodes, events } = desk(recordingSession(video, result));
    assert.match(nodes.get("ctx").innerHTML, /aria-label="Run"/);
    assert.doesNotMatch(nodes.get("ctx").innerHTML, /Save report|Save session/);
    ui.home();
    assert.deepEqual(events, ["home"]);
  }
});

test("The desk shows the values of the server and marks the laps the driver compares", () => {
  const data = recordingSession(video, fixture(), "analysis:alias.setup");
  const { ui, events } = desk(data);
  const metrics = { data: metricsOf(data), reload() {} };
  const html = () => renderToStaticMarkup(ReportView({ desk: ui, library: [], metrics }));
  for (const page of [html(), (ui.clear(), html())]) {
    const cars = page.split('aria-label="Cars"')[2].split("</table>")[0];
    // The best lap differs from the traces, so a client calculation would show 4.000.
    assert.match(cars, /Car 0.*3\.500.*20\.0.*Car 1.*3\.500.*20\.0/);
  }
  assert.doesNotMatch(html(), /checked=""/);
  ui.toggleLap(1, 0);
  const row = html().split('data-lap="')[2];
  assert.ok(row.startsWith("test/analysis/8/1"));
  assert.match(row, /checked=""/);
  assert.deepEqual(events, []);
});

test("A failed metrics read keeps the report usable and offers a retry", () => {
  const { ui } = desk(recordingSession(video, fixture(), "analysis:alias.setup"));
  const render = (metrics) => renderToStaticMarkup(ReportView({ desk: ui, library: [], metrics }));
  assert.match(render({ error: new Error("Offline"), reload() {} }), /role="alert"><span>Offline<\/span> <button[^>]*>Retry/);
  assert.match(render({ reload() {} }), /Working/);
});

test("A retained map redraws its lines when switching car or reference lap", () => {
  const data = recordingSession(video, fixture());
  data.cars.forEach(Object.freeze);
  const { ui, nodes } = desk(data);
  const canvas = nodes.get("chart");
  nodes.set("map", canvas);
  const layer = (mode) => {
    ui.course("map", mode);
    return canvas.background.layer;
  };
  ui.setLayer(2);
  const first = layer("accel");
  assert.equal(layer("accel"), first);
  ui.selectCar(1);
  assert.notEqual(layer("accel"), first);
  ui.go(3);
  const comparison = layer("compare");
  ui.promote(ui.state.selection[0], 1);
  assert.notEqual(layer("compare"), comparison);
  ui.turnSign(0);
});

test("Telemetry reuses only the current sector and display settings", () => {
  const { ui, context, nodes, languageChanges } = desk(
    recordingSession(video, fixture()),
  );
  const canvas = nodes.get("chart");
  const layer = (x) => {
    ui.state.q = x;
    ui.chart("chart", [4, 5, 7, 0]);
    return canvas.background?.layer;
  };
  canvas.clientWidth = 0;
  layer(0);
  assert.equal(canvas.background, undefined);
  canvas.clientWidth = 500;
  const first = layer(0);
  assert.ok(first);
  assert.equal(layer(12), first);
  const second = layer(70);
  assert.notEqual(second, first);
  canvas.clientWidth++;
  const larger = layer(72);
  assert.notEqual(larger, second);
  context.devicePixelRatio = 2;
  assert.notEqual(layer(73), larger);
  const scaled = layer(74);
  ui.changeLanguage();
  assert.equal(languageChanges(), 1);
  context.document.host.lang = "zh";
  const translated = layer(75);
  assert.notEqual(translated, scaled);
  ui.setUnits(0);
  assert.notEqual(layer(75), translated);
});
