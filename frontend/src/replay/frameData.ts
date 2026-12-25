import type { Sample } from "../types";
import { lowerBound, partitionPoint } from "./paths.ts";

// The playhead spans every frame. Recovery can only scan recorded rows.
function scanFrames(rows: Sample[], first: number, last: number) {
  const gaps: { from: number; to: number }[] = [];
  let cursor = first;
  let missing = 0;
  for (let i = lowerBound(rows, first); i < rows.length; i++) {
    const row = rows[i];
    if (row.frame > last) break;
    if (i && rows[i - 1].frame === row.frame) continue;
    if (row.observed) {
      if (row.frame > cursor) gaps.push({ from: cursor, to: row.frame - 1 });
      cursor = row.frame + 1;
    } else missing++;
  }
  if (cursor <= last) gaps.push({ from: cursor, to: last });
  return { gaps, missing };
}

// Every render during playback reads the same immutable track. Retain one interval per array.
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

export function frameNavigation({ gaps }: Summary, frame: number, firstLongGap: Gap | undefined) {
  const index = partitionPoint(gaps, frame, ended);
  const gap = gaps[index];
  const inside = gap && gap.from <= frame;
  const previousFrame = inside ? gap.from - 1 : gaps[index - 1]?.from;
  const after = inside ? gaps[index + 1] : gap;
  const target = inside || gap?.from === frame + 1 ? gap : (firstLongGap ?? gaps[0]);
  return { inside, previousFrame, after, target };
}
