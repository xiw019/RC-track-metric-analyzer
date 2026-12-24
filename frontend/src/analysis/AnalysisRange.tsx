import { useState } from "react";
import { ArrowLeftToLine, ArrowRightToLine, Pause, Play, RotateCcw, Scissors } from "lucide-react";
import type { Video } from "../types";
import { durationEnd, durationFrames, validRange, type rangeDetails } from "./range";
import "./analysis-range.css";

export type RangeEditor = {
  details: ReturnType<typeof rangeDetails>;
  start: number;
  end: number;
  change: (first: number, last: number, seekTo: number) => void;
};

const pad = (n: number, size = 2) => String(n).padStart(size, "0");
export function stamp(seconds: number) {
  const ms = Math.round(seconds * 1000);
  return pad(Math.floor(ms / 60000)) + ":" + pad(Math.floor(ms / 1000) % 60) + "." + pad(ms % 1000, 3);
}

function parseFrame(text: string, fps: number) {
  const value = text.trim();
  if (/^f\d+$/i.test(value)) return Number(value.slice(1));
  const match = /^(?:(\d+):([0-5]?\d)|(\d+))(?:\.(\d{1,3}))?$/.exec(value);
  if (!match) return NaN;
  const seconds = Number(match[1] ?? 0) * 60 + Number(match[2] ?? match[3]) + Number("0." + (match[4] ?? 0));
  return Math.round(seconds * fps);
}

function TimeField({ label, value, fps, accepts, commit }: {
  label: string;
  value: number;
  fps: number;
  accepts: (frame: number) => boolean;
  commit: (frame: number) => void;
}) {
  const [draft, setDraft] = useState<string>();
  const parsed = draft === undefined ? value : parseFrame(draft, fps);
  const valid = accepts(parsed);
  return (
    <input
      aria-label={"Analysis " + label + " time"}
      title={"F" + value + " · Enter minutes and seconds, seconds alone, or a frame such as F120"}
      value={draft ?? stamp(value / fps)}
      aria-invalid={!valid}
      spellCheck={false}
      onFocus={e => e.target.select()}
      onChange={e => setDraft(e.target.value)}
      onBlur={() => {
        if (draft !== undefined && valid) commit(parsed);
        setDraft(undefined);
      }}
      onKeyDown={e => {
        if (e.key === "Escape" && draft !== undefined) {
          setDraft(undefined);
          e.preventDefault();
        } else if (e.key === "Enter") {
          if (valid) e.currentTarget.blur();
          else e.currentTarget.select();
        }
      }}
    />
  );
}

export default function AnalysisRange({
  range: { start, end, change, details }, frame, video, disabled, previewing, onPreview,
}: {
  range: RangeEditor;
  frame: number;
  video: Video;
  disabled: boolean;
  previewing: boolean;
  onPreview?: () => void;
}) {
  const { fps } = video;
  const { first, last, clipped, kind } = details;
  const count = end - start + 1;
  const canStart = (n: number) => validRange(video, n, end);
  const canEnd = (n: number) => validRange(video, start, n);
  const setStart = (n: number) => change(n, end, n);
  const setEnd = (n: number) => change(start, n, n);
  const full = kind === "whole";
  return (
    <fieldset className="analysis-range" aria-label="Analysis range" disabled={disabled || first >= last}>
      <div className="ar-summary">
        <Scissors size={15} />
        <strong>Analysis range</strong>
        <span>{stamp(count / fps)} · {count.toLocaleString("en-US")} frames</span>
        {(!full || clipped) && (
          <button type="button" className="ar-preview" disabled={!onPreview} onClick={onPreview}
            title={onPreview ? `Play F${start} to F${end}` : "Preparing playback…"}>
            {previewing ? <><Pause size={13} /> Pause preview</> : <><Play size={13} /> Preview range</>}
          </button>
        )}
        <button type="button" disabled={full} onClick={() => change(first, last, first)}
          title="Reset the analysis range">
          <RotateCcw size={13} /> {clipped ? "Full clip" : "Full video"}
        </button>
      </div>
      <div className="ar-controls">
        <div className="ar-bound">
          <button type="button" onClick={() => setStart(frame)} disabled={!canStart(frame)}
            title="Start at the playhead (I)">
            <ArrowLeftToLine size={14} /> Set start
          </button>
          <TimeField label="start" value={start} fps={fps} accepts={canStart} commit={setStart} />
        </div>
        <div className="ar-bound">
          <button type="button" onClick={() => setEnd(frame)} disabled={!canEnd(frame)}
            title="Include the current frame and stop here (O)">
            <ArrowRightToLine size={14} /> Set end
          </button>
          <TimeField label="end" value={end} fps={fps} accepts={canEnd} commit={setEnd} />
        </div>
        <div className="ar-presets" role="group" aria-label="Duration from the playhead">
          {[10, 30, 60].map(seconds => {
            const stop = durationEnd(video, frame, seconds);
            return (
              <button key={seconds} type="button" disabled={stop === undefined}
                title={`Select ${seconds} seconds from the playhead, up to the end of the ${clipped ? "clip" : "video"}`}
                aria-pressed={!full && frame === start && count === durationFrames(fps, seconds)}
                onClick={() => stop !== undefined && change(frame, stop, frame)}>
                {seconds === 60 ? "1 min" : seconds + " s"}
              </button>
            );
          })}
        </div>
      </div>
      <span className="ar-error" role="alert">
        {clipped
          ? "Enter a time such as 01:15.500 or a frame such as F120. The end must follow the start and stay within the clip."
          : "Enter a time such as 01:15.500 or a frame such as F120. The end must follow the start and stay within the video."}
      </span>
    </fieldset>
  );
}
