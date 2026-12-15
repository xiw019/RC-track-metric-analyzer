import { useState } from "react";
import { ArrowLeftToLine, ArrowRightToLine, Pause, Play, RotateCcw, Scissors } from "lucide-react";
import "./analysis-range.css";

export type RangeEditor = {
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

function TimeField({ label, value, fps, min, max, commit }: {
  label: string;
  value: number;
  fps: number;
  min: number;
  max: number;
  commit: (frame: number) => void;
}) {
  const [draft, setDraft] = useState<string>();
  const parsed = draft === undefined ? value : parseFrame(draft, fps);
  const valid = parsed >= min && parsed <= max;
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
        if (e.key === "Escape") {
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
  range: { start, end, change }, frame, fps, frames, disabled, previewing, onPreview,
}: {
  range: RangeEditor;
  frame: number;
  fps: number;
  frames: number;
  disabled: boolean;
  previewing: boolean;
  onPreview?: () => void;
}) {
  const count = end - start + 1;
  const setStart = (n: number) => change(n, end, n);
  const setEnd = (n: number) => change(start, n, n);
  const full = start === 0 && end === frames - 1;
  return (
    <fieldset className="analysis-range" aria-label="Analysis range" disabled={disabled || frames < 2}>
      <div className="ar-summary">
        <Scissors size={15} />
        <strong>Analysis range</strong>
        <span>{stamp(count / fps)} · {count.toLocaleString("en-US")} frames</span>
        {!full && (
          <button type="button" className="ar-preview" disabled={!onPreview} onClick={onPreview}
            title={onPreview ? `Play F${start} to F${end}` : "Preparing playback…"}>
            {previewing ? <><Pause size={13} /> Pause preview</> : <><Play size={13} /> Preview range</>}
          </button>
        )}
        <button type="button" disabled={full} onClick={() => change(0, frames - 1, 0)}
          title="Reset the analysis range">
          <RotateCcw size={13} /> Full video
        </button>
      </div>
      <div className="ar-controls">
        <div className="ar-bound">
          <button type="button" onClick={() => setStart(frame)} disabled={frame >= end}
            title="Start at the playhead (I)">
            <ArrowLeftToLine size={14} /> Set start
          </button>
          <TimeField label="start" value={start} fps={fps} min={0} max={end-1} commit={setStart} />
        </div>
        <div className="ar-bound">
          <button type="button" onClick={() => setEnd(frame)} disabled={frame <= start}
            title="Include the current frame and stop here (O)">
            <ArrowRightToLine size={14} /> Set end
          </button>
          <TimeField label="end" value={end} fps={fps} min={start+1} max={frames-1} commit={setEnd} />
        </div>
        <div className="ar-presets" role="group" aria-label="Duration from the playhead">
          {[10, 30, 60].map(seconds => {
            const length = Math.max(2, Math.round(seconds * fps));
            const last = Math.min(frames - 1, frame + length - 1);
            return (
              <button key={seconds} type="button" disabled={frame >= frames - 1}
                title={`Select ${seconds} seconds from the playhead, up to the end of the video`}
                aria-pressed={count === length && !full}
                onClick={() => change(frame, last, frame)}>
                {seconds === 60 ? "1 min" : seconds + " s"}
              </button>
            );
          })}
        </div>
      </div>
      <span className="ar-error" role="alert">Enter a time such as 01:15.500 or a frame such as F120. The end must follow the start and stay within the video.</span>
    </fieldset>
  );
}
