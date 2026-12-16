import type { Video } from "../types";
import type { useAnalysisRange } from "./useAnalysisRange";
import { stamp } from "./AnalysisRange";

type Props = Pick<
  ReturnType<typeof useAnalysisRange>,
  "rangeKind" | "firstEnd" | "start" | "end"
> & {
  v: Video;
  changeRange: (first: number, last: number, seekTo: number) => void;
  setNotice: (message: string) => void;
};
export default function RangePresets({
  rangeKind,
  firstEnd,
  start,
  end,
  v,
  changeRange,
  setNotice,
}: Props) {
  return (
    <>
      <div className="segments" role="group" aria-label="How much of the video">
        {v.duration > 40 && (
          <button
            type="button"
            aria-pressed={rangeKind === "first"}
            onClick={() => changeRange(0, firstEnd, 0)}
          >
            First 30 s
          </button>
        )}
        <button
          type="button"
          aria-pressed={rangeKind === "part"}
          onClick={() =>
            setNotice(
              "Drag the ends of the bar under the video, or press I and O to mark the first and last frames.",
            )
          }
        >
          Choose part
        </button>
        <button
          type="button"
          aria-pressed={rangeKind === "whole"}
          onClick={() => changeRange(0, v.frames - 1, 0)}
        >
          Whole video
        </button>
      </div>
      <small>
        {stamp((end - start + 1) / v.fps)} from {stamp(start / v.fps)}
      </small>
    </>
  );
}
