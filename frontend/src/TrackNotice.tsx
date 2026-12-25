import { useState } from "react";
import { AlertTriangle, Check, LoaderCircle, X } from "lucide-react";

/** Whether Studio has a measured track for one recording or one Live view. */
export type TrackState = "recognizing" | "recognized" | "missing" | "partial" | "outdated" | "uneven";

type Props = {
  state: TrackState;
  /** Identifies the recording or camera view a dismissal belongs to. */
  source: string;
  /** Opens the manual track setup. */
  setUp?: () => void;
  /** Runs recognition again. */
  retry?: () => void;
  /** Opens the recognized track for checking. */
  review?: () => void;
  /** Opens the track limits when they leave out part of the track. */
  extend?: () => void;
  /** Tracks again with the current limits. */
  track?: () => void;
};

const dismissed = new Set<string>();

/** The one place that tells a driver whether the track was recognized. */
export default function TrackNotice({ state, source, setUp, retry, review, extend, track }: Props) {
  const [, update] = useState(0);
  if (state === "recognizing")
    return (
      <p className="banner trackNotice" role="status">
        <LoaderCircle className="spin" size={16} />
        Recognizing the track… Keep the camera still.
      </p>
    );
  if (state === "recognized")
    return (
      <p className="banner trackNotice" role="status">
        <Check size={16} />
        <span>Track recognized.</span>
        {review && <button type="button" onClick={review}>Review track</button>}
        {retry && <button type="button" onClick={retry}>Detect again</button>}
      </p>
    );
  // The results stay old until the next tracking, so nothing can dismiss this.
  if (state === "outdated")
    return (
      <section className="banner warn trackNotice" role="alert">
        <AlertTriangle size={22} />
        <div>
          <strong>These results use the previous track limits</strong>
          <p>The track limits changed after this tracking. Track again to measure positions and laps inside the new limits.</p>
        </div>
        {track && <button type="button" className="cta" onClick={track}>Track again</button>}
      </section>
    );
  const copy = {
    missing: ["Track not recognized", "Lap times and lap counts still work. The overhead map, speed, distance, acceleration and G-force need a track."],
    partial: ["Part of the track is not covered", "Cars were lost where they crossed the track limits. Position, speed and distance are missing there, and laps can be missed. Drag the outline over the missing lanes, save it, then choose Track again."],
    uneven: ["Check the track size", "The marked size does not match the shape of the floor in the picture. Speed and distance can be wrong. Count the tiles again and check that width and height are not exchanged."],
  }[state];
  const notice = state + "/" + source;
  if (dismissed.has(notice)) return null;
  return (
    <section className="banner warn trackNotice" role="alert">
      <AlertTriangle size={22} />
      <div>
        <strong>{copy[0]}</strong>
        <p>
          {copy[1]}
        </p>
      </div>
      {setUp && <button type="button" className="cta" onClick={setUp}>Set up track manually</button>}
      {state === "uneven" && review && <button type="button" className="cta" onClick={review}>Review track</button>}
      {extend && <button type="button" className="cta" onClick={extend}>Extend track limits</button>}
      {retry && <button type="button" onClick={retry}>Try again</button>}
      <button
        type="button"
        aria-label="Dismiss"
        onClick={() => {
          dismissed.add(notice);
          update((n) => n + 1);
        }}
      >
        <X size={17} />
      </button>
    </section>
  );
}
