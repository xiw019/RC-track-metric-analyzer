import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import * as selection from "../src/analysis/workbench/selection.ts";
import * as alignment from "../src/analysis/workbench/alignment.ts";
import { recordingSession } from "../src/analysis/workbench/session.ts";

// Exercise the same scripts that the desktop embeds. Layout and media decoding
// belong to browser tests, but routing and alignment need no device or video.
const source = [
  "controls",
  "visuals",
  "channels",
  "views",
  "timeline",
  "playback",
]
  .map((name) =>
    readFileSync(
      new URL("../src/analysis/workbench/" + name + ".js", import.meta.url),
      "utf8",
    ),
  )
  .join("\n");
function desk(
  input,
  picks = [
    [0, 0],
    [1, 0],
  ],
) {
  const canvas = () => {
    const ctx = new Proxy({}, { get: (obj, k) => obj[k] ?? (() => {}) });
    return { clientWidth: 500, clientHeight: 360, getContext: () => ctx };
  };
  let languageChanges = 0;
  const events = [],
    calls = [],
    nodes = new Map();
  const context = {
    devicePixelRatio: 1,
    Image: class {},
    window: { addEventListener() {} },
    getComputedStyle: () => ({ getPropertyValue: () => "#aaaaaa" }),
    cancelAnimationFrame() {},
    document: {
      createElement(tag) {
        if (tag === "canvas") return canvas();
        return {
          get innerHTML() {
            return this.textContent;
          },
        };
      },
      body: { appendChild() {} },
      documentElement: {},
      querySelector() {
        return null;
      },
      getElementById(id) {
        return nodes.get(id) ?? null;
      },
    },
  };
  for (const id of ["main", "ctx", "tools", "primary", "foot"])
    nodes.set(id, { style: {} });
  const ui = runInNewContext(
    '(()=>{"use strict";' +
      source +
      '\npaint=()=>{};return ({draw:(x)=>{q=x;chart("chart",[4,5,7,0])},mount:window.mountDesk,go,openRow,channelAt,loc,elapsed,page:()=>page,unavailable});})()',
    context,
  );
  ui.mount({
    data: input,
    library: [
      { id: "test", name: "Demo" },
      { id: "next", name: "Other" },
    ],
    choose: (id) => calls.push(id),
    onActivities: () => events.push("home"),
    exit: (mode) => events.push(mode),
    display: {
      alignment,
      selection,
      tr: (x) => x,
      toggleLanguage: () => languageChanges++,
      setUnit() {},
      speedTicks: () => [],
      speedStops: [],
      unit: "mph",
    },
  });
  if (!input.basic)
    for (const [car, lap] of picks) context.window.desk.toggleLap(car, lap);
  nodes.set("chart", canvas());
  return {
    ui,
    canvas,
    events,
    calls,
    nodes,
    context,
    languageChanges: () => languageChanges,
  };
}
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
    stats: { top_speed: 17, best_lap_time: 4, observed_fraction: 0.9 },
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
    bird: { finish: [] },
    chrono: {
      length: 20,
      path: Array(201).fill([0, 0]),
      cars: { 7: { laps: { 1: profile } }, 8: { laps: { 1: profile } } },
    },
  };
}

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
test("A reversed time axis leaves all cars in the workspace", () => {
  const data = fixture();
  data.chrono.cars[7].laps[1].time[10] = 0;
  const { ui, nodes } = desk(recordingSession(video, data));
  assert.equal(ui.page(), 1);
  assert.match(nodes.get("main").innerHTML, /Car 1/);
  assert.ok(ui.unavailable(3));
});
test("A parked car and a broken lap keep the full report and the other laps", () => {
  const data = fixture();
  const [first, second] = data.cars;
  const parked = {
    ...first,
    id: 1,
    name: "Parked",
    laps: [],
    stats: { ...first.stats, best_lap_time: null },
  };
  const broken = { ...second.laps[0], lap_number: 2, start_frame: 1350 };
  broken.end_frame = broken.start_frame + 40;
  broken.lap_time = 3.5;
  data.cars = [parked, first, { ...second, laps: [...second.laps, broken] }];
  const input = recordingSession(video, data);
  assert.equal(input.basic, false);
  const { ui, nodes, context, canvas } = desk(input, [
    [1, 0],
    [2, 0],
  ]);
  const html = () => nodes.get("main").innerHTML;
  assert.match(html(), /summaryTable/);
  assert.match(html(), /Parked/);
  // The broken lap shows its time, has no checkbox and opens the video.
  assert.match(html(), /3\.500/);
  assert.equal(html().match(/type="checkbox"/g).length, 2);
  assert.match(html(), /desk\.showLap\(2,1\)/);
  assert.doesNotMatch(html(), /NaN|Infinity|undefined/);
  context.window.desk.selectCar(0);
  assert.match(html(), /No complete laps/);
  context.window.desk.clear();
  nodes.set("map", canvas());
  // The parked car cannot be analyzed, so analysis starts with a usable lap.
  ui.go(3);
  assert.equal(ui.page(), 3);
  assert.equal(ui.loc(0, 0), 400);
  assert.doesNotMatch(html(), /NaN|Infinity|undefined/);
  context.window.desk.showLap(2, 1);
  assert.equal(ui.page(), 1);
});
test("A report without a racing line keeps lap times and the overhead view", () => {
  const data = fixture();
  data.chrono = { cars: { 7: { laps: {} }, 8: { laps: {} } } };
  const { ui, nodes } = desk(recordingSession(video, data), []);
  assert.match(nodes.get("main").innerHTML, /id="bird"/);
  assert.match(nodes.get("main").innerHTML, /4\.000/);
  assert.doesNotMatch(nodes.get("main").innerHTML, /NaN|Infinity|undefined/);
  ui.go(3);
  assert.equal(ui.page(), 1);
});
test("Opening another recording never exits into the editor", () => {
  for (const data of [null, fixture(), { ...fixture(), chrono: null }]) {
    const { ui, events, calls } = desk(recordingSession(video, data));
    ui.openRow(1);
    assert.deepEqual(calls, ["next"]);
    assert.deepEqual(events, []);
    ui.openRow(0);
    assert.equal(ui.page(), 1);
    ui.go(0);
    assert.deepEqual(events, ["home"]);
    ui.go(5);
    ui.go(6);
    assert.deepEqual(events, ["home", "scale", "select"]);
  }
});
test("Untracked clips allow replay while comparison and telemetry remain disabled", () => {
  const { ui, nodes } = desk(recordingSession(video, null));
  ui.go(2);
  ui.go(3);
  ui.go(4);
  assert.equal(ui.page(), 2);
  assert.match(nodes.get("main").innerHTML, /id="cam"/);
  assert.doesNotMatch(nodes.get("main").innerHTML, /id="bird"/);
});
test("full and partial reports return to Runs without archive controls", () => {
  for (const result of [fixture(), { ...fixture(), chrono: null }]) {
    const { ui, nodes, events } = desk(recordingSession(video, result));
    assert.match(nodes.get("ctx").innerHTML, /aria-label="Run"/);
    assert.doesNotMatch(nodes.get("ctx").innerHTML, /Save report|Save session/);
    ui.go(0);
    assert.deepEqual(events, ["home"]);
  }
});

test("A partial session uses only the laps shown for the selected car", () => {
  const data = fixture();
  data.cars = [data.cars[0]];
  data.cars[0].stats.best_lap_time = 3.123;
  const { nodes } = desk(recordingSession(video, data));
  const html = nodes.get("main").innerHTML;
  assert.doesNotMatch(html, /3\.123/);
  assert.equal(html.match(/4\.000/g).length, 3);
});

test("Telemetry reuses only the current sector and display settings", () => {
  const { ui, context, nodes, languageChanges } = desk(
    recordingSession(video, fixture()),
  );
  const canvas = nodes.get("chart");
  const layer = (x) => {
    ui.draw(x);
    return canvas.background.layer;
  };
  canvas.clientWidth = 0;
  ui.draw(0);
  assert.equal(canvas.background, undefined);
  canvas.clientWidth = 500;
  const first = layer(0);
  assert.equal(layer(12), first);
  const second = layer(70);
  assert.notEqual(second, first);
  canvas.clientWidth++;
  const larger = layer(72);
  assert.notEqual(larger, second);
  context.devicePixelRatio = 2;
  assert.notEqual(layer(73), larger);
  const scaled = layer(74);
  context.window.desk.changeLanguage();
  assert.equal(languageChanges(), 1);
  context.document.documentElement.lang = "zh";
  const translated = layer(75);
  assert.notEqual(translated, scaled);
  context.window.desk.setUnits(0);
  assert.notEqual(layer(75), translated);
});
