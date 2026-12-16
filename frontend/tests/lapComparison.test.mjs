import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { recordingSession } from "../src/analysis/workbench/session.ts";

// Exercise the same scripts that the desktop embeds. Layout and media decoding
// belong to browser tests, but routing and alignment need no device or video.
const source = ["controls", "visuals", "views", "timeline", "playback"]
  .map((name) =>
    readFileSync(
      new URL("../src/analysis/workbench/" + name + ".js", import.meta.url),
      "utf8",
    ),
  )
  .join("\n");
function desk(input, archived = false) {
  const events = [],
    calls = [],
    nodes = new Map();
  const context = {
    Image: class {},
    window: { addEventListener() {} },
    getComputedStyle: () => ({ getPropertyValue: () => "#aaaaaa" }),
    cancelAnimationFrame() {},
    document: {
      createElement() {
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
    source +
      "\npaint=()=>{};({mount:window.mountDesk,go,openRow,channelAt,loc,elapsed,page:()=>page,unavailable})",
    context,
  );
  ui.mount({
    data: input,
    library: [
      { id: "test", name: "Demo" },
      { id: "next", name: "Other" },
    ],
    choose: (id) => calls.push(id),
    exit: (mode) => events.push(mode),
    archived,
    display: { unit: "mph" },
  });
  return { ui, events, calls, nodes };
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
test("Opening another recording never exits into the editor", () => {
  for (const data of [null, fixture(), { ...fixture(), chrono: null }]) {
    const { ui, events, calls } = desk(recordingSession(video, data));
    ui.go(0);
    ui.openRow(1);
    assert.deepEqual(calls, ["next"]);
    assert.deepEqual(events, []);
    ui.openRow(0);
    assert.equal(ui.page(), 1);
    ui.go(0);
    assert.equal(ui.page(), 0);
    ui.go(5);
    ui.go(6);
    assert.deepEqual(events, ["scale", "select"]);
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
test("Read only sessions return to saved sessions without exposing editing actions", () => {
  const { ui, nodes, events } = desk(
    recordingSession(video, { ...fixture(), chrono: null }),
    true,
  );
  assert.doesNotMatch(nodes.get("tools").innerHTML, /All tools|Track setup/);
  assert.doesNotMatch(nodes.get("ctx").innerHTML, /Save session/);
  ui.go(0);
  assert.deepEqual(events, ["review"]);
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
