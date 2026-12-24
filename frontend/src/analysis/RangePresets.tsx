import { stamp, type RangeEditor } from "./AnalysisRange";

type Props = {
  range: RangeEditor;
  fps: number;
  setNotice: (message: string) => void;
};

export default function RangePresets({ range, fps, setNotice }: Props) {
  const { start, end, change, details } = range;
  const { first, last, clipped, kind, firstEnd } = details;
  return (
    <>
      <div className="segments" role="group" aria-label="How much of the video">
        {firstEnd !== undefined && (
          <button
            type="button"
            aria-pressed={kind === "first"}
            onClick={() => change(first, firstEnd, first)}
          >
            First 30 s
          </button>
        )}
        <button
          type="button"
          aria-pressed={kind === "part"}
          onClick={() =>
            setNotice(
              "Move the playhead and use Set start (I) and Set end (O) to mark the range.",
            )
          }
        >
          Choose part
        </button>
        <button
          type="button"
          aria-pressed={kind === "whole"}
          onClick={() => change(first, last, first)}
        >
          {clipped ? "Whole clip" : "Whole video"}
        </button>
      </div>
      <small>
        {stamp((end - start + 1) / fps)} from {stamp(start / fps)}
      </small>
    </>
  );
}
