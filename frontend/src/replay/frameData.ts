import type { Sample } from "../types";
import { lowerBound, partitionPoint } from "./paths.ts";

// The playhead spans every frame. Recovery can only scan recorded rows.
function scanFrames(rows: Sample[], first: number, last: number) {
  const gaps: { from: number; to: number }[] = [];
  const matches: number[] = [];
  let cursor = first;
  let omitted = Math.max(0, last - first + 1);
  let missing = 0;
  let candidates = 0;
  for (let i = lowerBound(rows, first); i < rows.length; i++) {
    const row = rows[i];
    if (row.frame > last) break;
    if (i && rows[i - 1].frame === row.frame) continue;
    omitted--;
    if (row.reidentified) matches.push(row.frame);
    if (row.observed) {
      if (row.frame > cursor) gaps.push({ from: cursor, to: row.frame - 1 });
      cursor = row.frame + 1;
    } else {
      missing++;
      if (row.recovery) candidates++;
    }
  }
  if (cursor <= last) gaps.push({ from: cursor, to: last });
  return { gaps, missing, omitted, candidates, matches };
}

// Player and monitor read the same immutable track. Retain one interval per array.
type Summary = ReturnType<typeof scanFrames>;
const summaries = new WeakMap<Sample[], { first: number; last: number; summary: Summary }>();

export function summarizeFrames(rows: Sample[], first: number, last: number) {
  const cached = summaries.get(rows);
  if (cached && cached.first === first && cached.last === last) return cached.summary;
  const summary = scanFrames(rows, first, last);
  summaries.set(rows, { first, last, summary });
  return summary;
}

type Gap = Summary["gaps"][number];
const ended = (gap: Gap, frame: number) => gap.to < frame;
const visited = (match: number, frame: number) => match <= frame;

export function frameNavigation({ gaps, matches }: Summary, frame: number, firstLongGap: Gap | undefined) {
  const index = partitionPoint(gaps, frame, ended);
  const gap = gaps[index];
  const inside = gap && gap.from <= frame;
  const previousFrame = inside ? gap.from - 1 : gaps[index - 1]?.from;
  const after = inside ? gaps[index + 1] : gap;
  const target = inside || gap?.from === frame + 1 ? gap : (firstLongGap ?? gaps[0]);
  const nextMatch = matches[partitionPoint(matches, frame, visited)] ?? matches[0];
  return { inside, previousFrame, after, target, nextMatch };
}

// Bound the table by video time even when hours of rows are absent.
export function nearbyFrames(rows: Sample[], frame: number, first: number, last: number) {
  const start = Math.max(first, Math.min(frame - 3, last - 6));
  const end = Math.min(start + 6, last);
  let i = lowerBound(rows, start);
  const window = [];
  for (let f = start; f <= end; f++) {
    while (i < rows.length && rows[i].frame < f) i++;
    window.push({ frame: f, sample: rows[i]?.frame === f ? rows[i] : undefined });
  }
  return window;
}
