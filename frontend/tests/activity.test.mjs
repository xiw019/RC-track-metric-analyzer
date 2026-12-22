import assert from "node:assert/strict";
import test from "node:test";
import {
  clipRange,
  initialActivity,
  nextSessionName,
  localDate,
  mapSources,
  matchingSessions,
  rangeInput,
  runChoices,
  revisions,
  updated,
} from "../src/activity/model.ts";

test("a track can use the calibration of an available Run independently of its original recording", () => {
  const sources = [
    { id: "camera", name: "12345678_A.mov", available: true },
    { id: "missing", name: "B.mov", available: false },
  ];
  const runs = [{ name: "Warmup", sources }];
  assert.deepEqual(mapSources([{ name: "Thursday", runs }]), [
    { id: "camera", name: "Thursday / Warmup / A.mov" },
  ]);
});

test("use the driving day even when local time crosses the UTC date", () => {
  assert.equal(localDate(new Date(2026, 11, 17, 23, 59)), "2026-12-17");
  assert.equal(localDate(new Date(2026, 11, 17, 0, 1)), "2026-12-17");
});

test("inclusive clip bounds and unknown ends retain source frame numbers", () => {
  assert.deepEqual(rangeInput("", ""), { start_frame: null, end_frame: null });
  assert.deepEqual(rangeInput("0", "1"), { start_frame: 0, end_frame: 1 });
  assert.deepEqual(rangeInput("400", ""), {
    start_frame: 400,
    end_frame: null,
  });
  assert.deepEqual(rangeInput("", "399"), {
    start_frame: null,
    end_frame: 399,
  });
  for (const [first, last] of [
    ["", "0"],
    ["2", "1"],
    ["25", "25"],
    ["-1", ""],
    ["5.2", "8"],
    ["NaN", "9"],
  ]) {
    assert.equal(rangeInput(first, last), null);
  }
  assert.deepEqual(clipRange({ frames: 900 }), { first: 0, last: 899 });
  const clip = { frames: 900, source_start: 400, source_end: 720 };
  assert.deepEqual(clipRange(clip), { first: 400, last: 720 });
  assert.deepEqual(clipRange(clip, { start_frame: 420 }), {
    first: 420, last: 720,
  });
  assert.deepEqual(clipRange(clip, { start_frame: 430, end_frame: 560 }), {
    first: 430, last: 560,
  });
});

test("select the exact link even when sessions share a recording and name", () => {
  const activity = (id) => ({
    id,
    name: "Practice",
    runs: [{ sources: [{ id: "view" + id, asset_id: "car" }] }],
  });
  const items = [activity("1"), activity("2")];
  assert.equal(initialActivity(items, "view2"), items[1]);
  assert.equal(initialActivity(items, "car"), items[0]);
  assert.equal(initialActivity([], "none"), undefined);
  const renamed = { ...items[1], name: "Thursday" };
  assert.deepEqual(updated(items, renamed), [renamed, items[0]]);
  assert.equal(items[1].name, "Practice");
});

test("track picker keeps older revisions available with stable identity", () => {
  const list = revisions([
    {
      name: "Oval",
      layouts: [
        {
          name: "Club",
          revisions: [
            { id: "old", number: 1 },
            { id: "latest", number: 2 },
          ],
        },
      ],
    },
  ]);
  assert.deepEqual(
    list.map((v) => [v.id, v.label]),
    [
      ["old", "Oval / Club / v1"],
      ["latest", "Oval / Club / v2"],
    ],
  );
});

test("run choices keep link identity, filter missing assets and distinguish repeated cameras", () => {
  const link = { name: "12345678_A.mov", available: true, tracked: true };
  const session = {
    name: "Practice",
    runs: [
      { name: "Run 1", sources: [] },
      { name: "Run 2", sources: [{ ...link, id: "one" }] },
      {
        name: "Run 3",
        sources: [
          { ...link, id: "two" },
          { ...link, id: "three" },
          { ...link, available: false },
        ],
      },
    ],
  };
  assert.deepEqual(
    runChoices(session).map(({ id, name }) => [id, name]),
    [
      ["one", "Practice / Run 2"],
      ["two", "Practice / Run 3 / 1 · A.mov"],
      ["three", "Practice / Run 3 / 2 · A.mov"],
    ],
  );
});

test("direct imports pick a free Session name without relabeling older visits", () => {
  assert.equal(nextSessionName([]), "Session 1");
  assert.equal(nextSessionName([{ name: " session 2 " }]), "Session 3");
});

test("session search keeps the catalogue order and resolves only linked events", () => {
  const items = [
    { name: "Sprint", track_name: "Oval", date: "2026-12-02", event_id: "a" },
    { name: "Club run", track_name: "", date: "2026-12-03", event_id: null },
    {
      name: "Practice",
      track_name: "",
      date: "2026-12-03",
      event_id: "missing",
    },
  ];
  const events = new Map([["a", { name: "Club night" }]]);
  assert.equal(matchingSessions(items, events, "  "), items);
  assert.deepEqual(
    matchingSessions(items, events, " CLub "),
    items.slice(0, 2),
  );
  assert.deepEqual(matchingSessions(items, events, "oval"), [items[0]]);
  assert.deepEqual(matchingSessions(items, events, "12-03"), items.slice(1));
  events.set("a", { name: "New name" });
  assert.deepEqual(matchingSessions(items, events, "club"), [items[1]]);
  assert.deepEqual(matchingSessions(items, events, "missing"), []);
});
