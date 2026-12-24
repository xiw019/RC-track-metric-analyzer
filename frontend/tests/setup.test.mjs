import test from "node:test";
import assert from "node:assert/strict";
import { cropForCar, placeCar, placeSelection, selectionTarget } from "../src/analysis/selection.ts";
import { completedLimits, editorSource, fetchSavedReport, tracksVersion, withoutLimits } from "../src/library/recording.ts";
import { openRecording } from "../src/library/openRecording.ts";
import { captureDraft, restoreDraft } from "../src/library/drafts.ts";

const green = { id: 1, name: "Green", bbox: [20, 20, 20, 10] };
const red = { id: 2, name: "Red", bbox: [96, 70, 18, 12] };
const video = { id: "practice", width: 128, height: 90, frames: 300 };
const cal = { points: [], finish: [], width: 0.5, height: 0.5 };
const initial = {
  cars: [],
  active: 0,
  start: 0,
  end: 299,
  correcting: false,
  tiles: true,
  mode: "select",
  returnTo: "select",
  cal,
};

test("Every editor read and write verifies the selected Session, Run and link", async (t) => {
  const source = editorSource({ id: "camera", name: "Oval", sessionId: "s", runId: "r" });
  const headers = { "X-RC-Session": "s", "X-RC-Run": "r", "X-RC-Source": "camera" };
  let reply = { ...headers, "X-RC-Tracks": "original" };
  const paths = [];
  t.mock.method(globalThis, "fetch", async (url, init) => {
    assert.deepEqual(init.headers, init.body ? { ...headers, "Content-Type": "application/json" } : headers);
    paths.push(url);
    return Response.json({ id: "camera", source_start: 0, video: { id: "camera" } }, { headers: reply });
  });
  await source.metadata();
  await source.report();
  await source.request("/timing", { method: "PUT", body: "{}" });
  assert.deepEqual(paths, ["/videos/camera", "/videos/camera/results", "/videos/camera/timing"].map((s) => "/api" + s));
  for (const field of Object.keys(headers)) {
    reply = { ...headers, [field]: "different" };
    await assert.rejects(source.report(), /does not match/);
    await assert.rejects(source.metadata(), /unavailable/);
  }
  reply = {};
  await assert.rejects(source.request("/calibration/inspect"), /unavailable/);
});

test("Each edit uses its displayed report version after another read or a successful rename", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const report = { video, start_frame: 0, end_frame: 299, cars: [green] };
  const edits = [];
  let version = "original";
  t.mock.method(globalThis, "fetch", async (url, init) => {
    const headers = { ...init.headers, "X-RC-Tracks": version };
    if (init.method) {
      edits.push([init.method, url.split("/").at(-1), init.headers["X-RC-Tracks"]]);
      return Response.json({ id: 1 }, { headers });
    }
    return Response.json(report, { headers });
  });
  const before = await source.report();
  assert.deepEqual(JSON.parse(JSON.stringify(before)), report);
  assert.equal((await source.refresh(before))[tracksVersion], "original");
  const draft = captureDraft(video, before, cal, { ...initial, cars: [red] });
  version = "other";
  const after = await source.report();
  assert.equal(await source.refresh(before), "changed");
  assert.equal(restoreDraft(draft, video, after, cal), undefined);
  assert.deepEqual(restoreDraft(draft, video, before, cal).cars, [red]);
  await source.track(before, "/track", { keep_prefix: true });
  await source.track(after, "/recover", {});
  version = "renamed";
  const next = await source.rename(before, 1, "Blue");
  assert.equal(next, "renamed");
  await source.track({ ...before, [tracksVersion]: next }, "/track", {});
  await source.track(null, "/track", {});
  assert.deepEqual(edits, [
    ["POST", "track", "original"], ["POST", "recover", "other"],
    ["PATCH", "1", "original"], ["POST", "track", "renamed"], ["POST", "track", "none"],
  ]);
});

test("A conflict during measurement requires reopening while a transient read remains retryable", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const current = { video, [tracksVersion]: "before" };
  let headers = { "X-RC-Conflict": "tracks" };
  let status = 409;
  t.mock.method(globalThis, "fetch", async () =>
    Response.json({ detail: "Localized server message" }, { status, headers }));
  assert.equal(await source.refresh(current), "changed");
  status = 503;
  assert.equal(await source.refresh(current), null);
  status = 409;
  headers = {};
  assert.equal(await source.refresh(current), null);
});

test("Missing or invalid track versions cannot authorize edits or silently refresh a report", async (t) => {
  const source = editorSource({ sessionId: "s", runId: "r", id: video.id });
  const current = { video, [tracksVersion]: "initial" };
  let writes = 0;
  let reply;
  t.mock.method(globalThis, "fetch", async (_, init) => {
    if (init.method) writes++;
    const headers = { ...init.headers };
    delete headers["X-RC-Tracks"];
    if (reply) headers["X-RC-Tracks"] = reply;
    return Response.json({ video }, { headers });
  });
  const invalid = /Reopen this Run/;
  for (const version of [undefined, "none"]) {
    reply = version;
    await assert.rejects(source.report(), invalid);
    assert.equal(await source.refresh(current), null);
    const report = { video, [tracksVersion]: version };
    await assert.rejects(source.rename(report, 1, "Blue"), invalid);
    await assert.rejects(source.track(report, "/track", {}), invalid);
    await assert.rejects(source.track(null, "/recover", {}), invalid);
  }
  assert.equal(writes, 0);
  await assert.rejects(source.rename(current, 1, "Blue"), invalid);
  assert.equal(writes, 1);
  const controller = new AbortController();
  reply = "initial";
  const pending = source.report(controller.signal);
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
});

test("A draft follows a renamed Run but cannot move with a reassigned link", async (t) => {
  const choice = { sessionId: "s", runId: "r", id: video.id, name: "Warmup" };
  const metadata = { ...video, source_start: 0, source_end: 299, calibration: cal, tracked: false };
  t.mock.method(globalThis, "fetch", async (_, init) => Response.json(metadata, { headers: init.headers }));
  const draft = captureDraft(metadata, null, cal, { ...initial, cars: [green] });
  const drafts = new Map([[editorSource(choice).key, draft]]);
  const open = (changes) => openRecording(
    { source: { ...choice, ...changes }, sources: [choice] }, drafts, new AbortController().signal,
  );
  assert.deepEqual((await open({ name: "Practice" })).draft.cars, [green]);
  assert.equal((await open({ sessionId: "other" })).draft, undefined);
  assert.equal((await open({ runId: "other" })).draft, undefined);
});

test("A saved report belongs to the requested Session, Run and source", async (t) => {
  const owner = { sessionId: "s", runId: "r", linkId: "camera" };
  const report = { session_id: "s", run_id: "r", result: { video: { id: "camera" } } };
  let payload = report;
  t.mock.method(globalThis, "fetch", async (path, init) => {
    assert.equal(path, "/api/activities/s/runs/r/sources/camera/report");
    assert.equal(init.method ?? "GET", "GET");
    return Response.json(payload);
  });
  assert.deepEqual(await fetchSavedReport(owner), report.result);
  for (const invalid of [
    { session_id: "other" }, { run_id: "other" }, { result: { video: { id: "other" } } },
  ]) {
    payload = { ...report, ...invalid };
    await assert.rejects(fetchSavedReport(owner), /does not match this Run source/);
  }
  const controller = new AbortController();
  const pending = fetchSavedReport(owner, controller.signal);
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
});

test("A click centres the box and keeps all four edges inside the frame", () => {
  const pick = (x, y, size = video) =>
    placeSelection({ video: size, cars: [], sameFrame: true, x, y }).cars[0].bbox;
  assert.deepEqual(pick(64, 45), [44, 31, 40, 28]);
  assert.deepEqual(pick(0, 0), [0, 0, 40, 28]);
  assert.deepEqual(pick(127, 89), [88, 62, 40, 28]);
  assert.deepEqual(pick(5, 4, { width: 12, height: 8 }), [0, 0, 12, 8]);
});

test("A redraw keeps the target size and identity while a suggestion adds a car", () => {
  const pick = { video, cars: [red], sameFrame: true, redraw: red, x: 35, y: 20 };
  assert.deepEqual(placeSelection(pick), { cars: [{ ...red, bbox: [26, 14, 18, 12] }], active: 2 });
  const box = green.bbox;
  assert.deepEqual(placeSelection({ ...pick, box }).cars, [{ ...red, bbox: box }]);
  assert.deepEqual(placeSelection({ ...pick, box, detected: true }), {
    cars: [{ ...green, name: "Car 01" }, red], active: 1,
  });
});

test("A correction keeps the first identity only on the original frame", () => {
  const pick = { video, cars: [], sameFrame: true, prior: red, x: 50, y: 40 };
  const bbox = [30, 26, 40, 28];
  assert.deepEqual(placeSelection(pick), { cars: [{ ...red, bbox, reportId: red.id }], active: 2 });
  assert.deepEqual(placeSelection({ ...pick, sameFrame: false, cars: [red], redraw: red }), {
    cars: [{ id: 1, name: "Car 01", bbox }], active: 1,
  });
});

test("Drawing more cars preserves existing detections, names and saved boxes", () => {
  const second = placeCar([green], red.bbox);
  assert.deepEqual(second.cars, [green, { ...red, name: "Car 02" }]);
  assert.equal(second.active, 2);
  const third = placeCar([green, red], [66, 22, 19, 11]);
  assert.deepEqual(third.cars.slice(0, 2), [green, red]);
  assert.equal(third.active, 3);
});

test("A slightly different box for the same car focuses it without a duplicate", () => {
  const cars = [green, red];
  const box = [93, 69, 28, 18];
  assert.equal(selectionTarget(cars, box), red);
  assert.equal(selectionTarget([green], red.bbox), undefined);
  assert.deepEqual(placeCar(cars, box), { cars, active: 2 });
  assert.equal(placeCar(cars, [110, 70, 18, 12]).cars.length, 3);
});

test("Only explicit redraw changes a box and it cannot replace another car", () => {
  const box = [80, 52, 17, 15];
  const next = placeCar([green, red], box, red.id);
  assert.deepEqual(next.cars, [green, { ...red, bbox: box }]);
  assert.equal(next.active, 2);
  assert.ok(placeCar([green, red], green.bbox, red.id).error);
  assert.ok(placeCar([green], box, red.id).error);
});

test("The sixth car can be redrawn and a removed slot can be reused", () => {
  let cars = [];
  for (let i = 0; i < 6; i++)
    cars = placeCar(cars, [20 * i, 15, 16, 8]).cars;
  const box = [10, 40, 16, 8];
  assert.ok(placeCar(cars, box).error);
  assert.equal(placeCar(cars, box, 6).cars.length, 6);
  assert.equal(placeCar(cars, cars[3].bbox).active, 4);
  const added = placeCar(cars.filter((c) => c.id !== 2), box);
  assert.deepEqual(added.cars.map((c) => c.id), [1, 2, 3, 4, 5, 6]);
  assert.equal(added.active, 2);
});

test("Resuming a correction keeps the first name without reusing it for subsequent cars", () => {
  const corrected = placeCar([], red.bbox, undefined, green);
  assert.deepEqual(corrected.cars, [{ ...green, bbox: red.bbox, reportId: green.id }]);
  assert.equal(placeCar(corrected.cars, green.bbox, undefined, green).active, 2);
});

test("Car thumbnails stay within the frame even at a corner", () => {
  for (const box of [
    [0, 0, 40, 12],
    [120, 72, 8, 18],
    [0, 0, 128, 90],
  ]) {
    const [x, y, w, h] = cropForCar(box, 128, 90).split(" ").map(Number);
    assert.ok(x >= 0 && x + w <= 128 && y >= 0 && y + h <= 90);
    assert.equal(w, 2 * h);
    assert.ok(x <= box[0] + box[2] / 2 && x + w >= box[0] + box[2] / 2);
    assert.ok(y <= box[1] + box[3] / 2 && y + h >= box[1] + box[3] / 2);
  }
});

test("An untouched setup and a completed analysis need no draft", () => {
  assert.equal(captureDraft(video, null, cal, initial), undefined);
  const result = {
    start_frame: 60,
    end_frame: 90,
    cars: [{ ...green, samples: [{}] }],
  };
  const setup = { ...initial, start: 60, end: 90, cars: [{ ...green, reportId: green.id }], active: 1 };
  assert.equal(captureDraft(video, result, cal, setup), undefined);
  const draft = captureDraft(video, result, cal, { ...setup, end: 110 });
  assert.equal(restoreDraft(draft, video, result, cal).frame, 60);
  assert.equal(JSON.stringify(draft).includes("samples"), false);
  assert.equal(
    restoreDraft(draft, video, { ...result, cars: [red] }, cal),
    undefined,
  );
});

const clip = { ...video, source_start: 40, source_end: 190 };
const clipSetup = { ...initial, start: 40, end: 190 };

test("Opening a Run at its linked clip bounds leaves no draft", () => {
  assert.equal(captureDraft(clip, null, cal, clipSetup), undefined);
});

test("An explicit whole recording range differs from the clip defaults", () => {
  const draft = captureDraft(clip, null, cal, initial);
  assert.ok(draft);
  assert.deepEqual([draft.start, draft.end], [0, 299]);
});

test("Legacy results use the clip end and retain cleared or correcting selections", () => {
  const result = { start_frame: 65, cars: [green] };
  const setup = { ...clipSetup, start: 65, cars: [{ ...green, reportId: green.id }] };
  const capture = (changes) =>
    captureDraft(clip, result, cal, { ...setup, ...changes });
  assert.deepEqual(capture({ cars: [] })?.cars, []);
  assert.equal(capture({ correcting: true })?.correcting, true);
  assert.equal(capture({}), undefined);
});

test("Changing either clip boundary invalidates an unfinished selection", () => {
  const draft = captureDraft(clip, null, cal, { ...clipSetup, cars: [green] });
  assert.deepEqual(restoreDraft(draft, clip, null, cal).cars, [green]);
  for (const change of [{ source_start: 41 }, { source_end: 189 }]) {
    assert.equal(restoreDraft(draft, { ...clip, ...change }, null, cal), undefined);
  }
});

test("Changing a box or replacing its report link retains the draft", () => {
  const result = { start_frame: 0, end_frame: 299, cars: [green] };
  const capture = (car) =>
    captureDraft(video, result, cal, { ...initial, cars: [car] });
  const renamed = { ...green, reportId: green.id, name: "Mint" };
  const moved = { ...green, reportId: green.id, bbox: [21, 20, 20, 10] };
  for (const car of [renamed, moved, green]) {
    assert.deepEqual(restoreDraft(capture(car), video, result, cal).cars, [car]);
  }
  const same = { bbox: [...green.bbox], name: green.name, id: green.id, reportId: green.id };
  assert.equal(capture(same), undefined);
});

test("Unfinished timing and car inputs belong to one recording and scale", () => {
  const pending = { ...cal, finish: [[50, 30]], finish_reference: 0 };
  const setup = {
    ...initial,
    mode: "finish",
    cal: pending,
    cars: [green, red],
    active: 2,
    start: 54,
  };
  const draft = captureDraft(video, null, cal, setup);
  const restored = restoreDraft(draft, video, null, cal);
  assert.equal(restored.frame, 0);
  assert.equal(restored.start, 54);
  assert.deepEqual(restored.cars, [green, red]);
  assert.equal(restored.active, 2);
  assert.deepEqual(restored.cal.finish, pending.finish);
  assert.equal(
    restoreDraft(draft, { ...video, id: "other" }, null, cal),
    undefined,
  );
  assert.equal(
    restoreDraft(draft, video, null, { ...cal, width: 3 }),
    undefined,
  );
  assert.equal(
    restoreDraft(draft, { ...video, lens: { rms: 1 } }, null, cal),
    undefined,
  );
});

const mapped = {
  ...cal,
  points: [[0, 0], [90, 0], [90, 70], [0, 70]],
  reference: 0,
  use_grid: false,
  drive_mask: null,
  limits_checked: false,
};
const outline = { outer: [[0, 0], [80, 0], [80, 60]], holes: [] };
const checked = { ...mapped, limits_checked: true, drive_mask: outline };
const cleared = { ...checked, drive_mask: null };

test("A lens change drops saved and draft limits without changing marks", () => {
  const draft = { ...checked, points: checked.points.slice(0, 2), finish: [[1, 9]] };
  assert.deepEqual(withoutLimits(draft), { ...draft, drive_mask: null, limits_checked: false });
  assert.deepEqual(withoutLimits(cleared), mapped);
  assert.equal(withoutLimits(cal), cal);
  assert.equal(draft.drive_mask, outline);
});

test("A skipped check can recover only the first outline on identical inputs", () => {
  const fresh = { ...video, calibration: checked };
  assert.equal(completedLimits(video, mapped, fresh), checked);
  assert.equal(completedLimits(video, mapped, { ...fresh, calibration: cleared }), cleared);
  assert.equal(completedLimits(video, cleared, fresh), null);
  assert.equal(completedLimits(video, checked, fresh), null);
  for (const change of [
    { id: "other" }, { lens: { rms: 1 } }, { frames: 290 }, { fps: 60 },
    { source_start: 1 }, { source_end: 50 }, { calibration: null },
    { calibration: mapped }, { calibration: { ...checked, width: 10 } },
    { calibration: { ...checked, finish: [[0, 0], [1, 1]] } },
  ]) assert.equal(completedLimits(video, mapped, { ...fresh, ...change }), null);
  assert.equal(completedLimits(video, { ...mapped, use_grid: true }, {
    ...fresh, grid: [4, 6], calibration: { ...checked, use_grid: true },
  }), null);
});

test("A completed limits check keeps car selections and pending finish marks", () => {
  const carsOnly = captureDraft(video, null, mapped, {
    ...initial, cars: [green], cal: mapped,
  });
  assert.deepEqual(restoreDraft(carsOnly, video, null, checked).cal, checked);
  const pending = { ...mapped, finish: [[10, 20]], finish_reference: 12 };
  const draft = captureDraft(video, null, mapped, {
    ...initial, cars: [green], cal: pending, mode: "finish",
  });
  for (const saved of [checked, cleared]) {
    const restored = restoreDraft(draft, video, null, saved);
    assert.deepEqual(restored.cars, [green]);
    assert.equal(restored.frame, 12);
    assert.deepEqual(restored.cal, { ...saved, finish: pending.finish, finish_reference: 12 });
  }
  assert.deepEqual(draft.cal, pending);
});

test("New automatic limits stay off a changed projection, drawn outline or explicit clear", () => {
  const drawn = { ...mapped, drive_mask: { ...outline, outer: [...outline.outer, [0, 30]] } };
  for (const pending of [
    { ...mapped, width: 4 },
    { ...mapped, reference: 50 },
    { ...mapped, use_grid: true },
    { ...mapped, tile_points: [[0, 0, 0, 0]] },
    { ...mapped, points: mapped.points.slice(0, 3) },
    drawn,
    cleared,
  ]) {
    const draft = captureDraft(video, null, mapped, { ...initial, cal: pending });
    assert.deepEqual(restoreDraft(draft, video, null, checked).cal, pending);
  }
});

test("Only the first limits check can change a draft's saved calibration", () => {
  const capture = (saved) => captureDraft(video, null, saved, {
    ...initial, cal: saved, cars: [green],
  });
  const draft = capture(mapped);
  for (const saved of [
    { ...checked, width: 4 },
    { ...checked, finish: [[0, 0], [6, 8]] },
    { ...checked, finish_reference: 40 },
    { ...checked, limits_checked: false },
  ]) assert.equal(restoreDraft(draft, video, null, saved), undefined);
  assert.equal(restoreDraft(draft, { ...video, lens: { rms: 1 } }, null, checked), undefined);
  assert.equal(restoreDraft(capture(cleared), video, null, checked), undefined);
  assert.equal(restoreDraft(capture(checked), video, null, cleared), undefined);
  const drawn = { ...checked, limits_checked: false };
  assert.equal(restoreDraft(capture(drawn), video, null, checked), undefined);
});
