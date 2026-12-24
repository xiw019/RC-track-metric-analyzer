import assert from "node:assert/strict";
import test from "node:test";
import {
  chooseSource,
  clipRange,
  nextSessionName,
  localDate,
  viewName,
  matchingSessions,
  rangeInput,
  resumeJob,
  runChoices,
  runTarget,
  revisions,
  updated,
} from "../src/activity/model.ts";

test("all saved Live clocks recheck adoption while unmeasured recordings stay in setup", () => {
  const raw = { available: true, tracked: false };
  const report = { available: false, tracked: true };
  for (const sources of [[], [raw], [raw, raw]]) {
    assert.equal(runTarget({ sources }), sources.length === 1 ? raw : undefined);
    assert.equal(runTarget({ sources, timing: true }), "results");
    assert.equal(runTarget({ sources, timing: true, has_choice: true }), "results");
    assert.equal(runTarget({ sources, has_choice: true }), "results");
  }
  assert.equal(runTarget({ sources: [report] }), report);
  assert.equal(runTarget({ sources: [report], timing: true }), "results");
  assert.equal(runTarget({ sources: [raw, report] }), "results");
});

test("track references and reports share labels without generated recording prefixes", () => {
  assert.equal(viewName("Thursday", "Warmup", "12345678_A.mov"), "Thursday / Warmup / A.mov");
  assert.equal(viewName("Friday", "Run 2", "front_A.mov"), "Friday / Run 2 / front_A.mov");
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

test("resume the first available job by link even when Sessions share a name and asset", () => {
  const [asset, left, right, offline, side] = ["a", "b", "c", "d", "e"].map((id) => id.repeat(24));
  const link = (id, available = true) => ({
    id,
    asset_id: asset,
    name: "Race.mov",
    available,
  });
  const activity = (id, sources) => ({
    id,
    name: "Practice",
    runs: [{ id: "run" + id, name: "Morning", sources }],
  });
  const items = [
    activity("1", [link(left), link(offline, false)]),
    activity("2", [link(side), link(right)]),
  ];
  const jobs = [asset, offline, right, left].map((video_id, id) => ({
    id: String(id),
    session_id: video_id === right ? "2" : "1",
    run_id: video_id === right ? "run2" : "run1",
    video_id,
  }));
  const sources = runChoices(items[1]);
  assert.deepEqual(resumeJob(items, jobs), {
    job: jobs[2],
    source: sources[1],
    sources,
  });
  assert.equal(resumeJob(items, jobs.slice(0, 2)), undefined);
  const malformed = ["", " ", "../other", null, 7].map((id) => ({ ...jobs[3], id }));
  assert.equal(resumeJob(items, malformed), undefined);
  assert.equal(resumeJob(items, [...malformed, jobs[2]]).job, jobs[2]);
  assert.equal(resumeJob([], jobs), undefined);
  assert.equal(resumeJob(items, []), undefined);
  const pending = [{ id: "2", run_count: 1 }, items[0]];
  assert.deepEqual(resumeJob(pending, jobs), { detailId: "2" });
  for (const video_id of [undefined, null, "", "../other", 42, [right]]) {
    const broken = { ...jobs[2], video_id };
    assert.equal(resumeJob(pending, [broken]), undefined);
    assert.equal(resumeJob(pending, [broken, jobs[3]]).job, jobs[3]);
  }
  assert.equal(resumeJob(items, [{ ...jobs[2], run_id: "run1" }]), undefined);
  assert.equal(resumeJob(items, [{ ...jobs[2], session_id: "1" }]), undefined);
  assert.equal(resumeJob(items, [{ ...jobs[2], session_id: undefined }]), undefined);
  assert.equal(resumeJob(items, [{ ...jobs[2], run_id: undefined }]), undefined);
  assert.equal(resumeJob(items.slice(0, 1), jobs).job, jobs[3]);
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

test("Run choices preserve split recordings and multiple views without inventing data-only sources", () => {
  const link = { asset_id: "asset", name: "12345678_A.mov", available: true };
  const session = {
    id: "session",
    name: "Practice",
    runs: [
      { id: "timing", name: "Run 1", timing: true, sources: [] },
      {
        id: "early",
        name: "Run 2",
        sources: [{ ...link, id: "one", end_frame: 399 }],
      },
      {
        id: "late",
        name: "Run 3",
        sources: [
          { ...link, id: "two", start_frame: 400 },
          { ...link, id: "gone", available: false },
          { ...link, id: "three", asset_id: "other-camera" },
        ],
      },
    ],
  };
  const sources = runChoices(session);
  assert.deepEqual(
    sources.map(({ sessionId, runId, id, name }) => [
      sessionId, runId, id, name,
    ]),
    [
      ["session", "early", "one", "Practice / Run 2"],
      ["session", "late", "two", "Practice / Run 3 / 1 · A.mov"],
      ["session", "late", "three", "Practice / Run 3 / 3 · A.mov"],
    ],
  );
  assert.deepEqual(chooseSource(sources, "two"), { source: sources[1], sources });
  for (const id of ["asset", "gone", "timing", "late"])
    assert.equal(chooseSource(sources, id), undefined);
});

test("Run choices skip offline cameras without renumbering or rescanning links", () => {
  let reads = 0;
  const sources = Array.from({ length: 8 }, (_, index) => ({
    get id() { reads++; return "link" + index; },
    available: index !== 0 && index !== 3,
    name: "A.mov",
  }));
  const runs = [{ id: "r", name: "Heat", sources }];
  const choices = runChoices({ id: "s", name: "Club", runs });
  assert.deepEqual(choices, [2, 3, 5, 6, 7, 8].map((number) => ({
    id: "link" + (number - 1), sessionId: "s", runId: "r",
    name: "Club / Heat / " + number + " · A.mov",
  })));
  assert.ok(reads <= 2 * sources.length, `Read ${reads} IDs for ${sources.length} links`);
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
