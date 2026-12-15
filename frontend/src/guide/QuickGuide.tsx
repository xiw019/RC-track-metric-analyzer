import { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  BookOpen,
  ChevronRight,
  Upload,
  X,
} from "lucide-react";
import { nextHint, steps, type Progress, type Step } from "./flow";
import TrackExample from "./TrackExample";
import "./guide.css";

const lessons = {
  Video: {
    title: "Start with a steady view",
    body: (
      <>
        <p>
          Mount a phone or camera on a tripod above track level. Film
          horizontally and tilt down until every turn, the tile seams and the
          finish straight fit in the frame. Keep the camera still.
        </p>
        <p>
          Import your video and pause where the cars are easy to tell apart. In{" "}
          <b>Analysis range</b>, try <b>30 s</b> or press <kbd>I</kbd> and{" "}
          <kbd>O</kbd> to set the start and end.
        </p>
      </>
    ),
    tip: "Avoid pans and zooms. Use Space to play or pause and the arrow keys to step through frames. Preview range checks the clip without trimming your file. The recording menu keeps drafts until you close or reload Studio.",
  },
  Scale: {
    title: "Turn tiles into a track map",
    body: (
      <>
        <p>
          Studio detects seams between 50 cm tiles. Open <b>Review grid</b>.
          Each blue square should cover one tile, even at the far end of
          the track.
        </p>
        <p>
          Drag any misplaced dot to where two seams meet. Choose{" "}
          <b>Save calibration</b> to create the overhead map. Studio uses
          the tile size to measure distance and speed.
        </p>
      </>
    ),
    tip: "No grid? Choose Mark corners. Mark the top left, top right, bottom right and bottom left of a rectangle. Enter the tile counts across and down. Choose Find seams from corners for extra points or save the four corners. On other surfaces, choose Custom size and enter measurements in meters.",
  },
  Finish: {
    title: "Draw across one lane",
    body: (
      <>
        <p>
          Choose <b>Set finish line</b>. On the overhead map, drag from one edge
          of the lane to the other. Pick a straight each car passes once per
          lap.
        </p>
        <p>
          Adjust A and B, then choose <b>Save finish line</b>. A lap needs two
          crossings in the same direction.
        </p>
      </>
    ),
    tip: "Keep the line clear of neighboring lanes. You can time laps on a fixed camera image without a scale. In Replay, choose Finish line on the map to update every car’s times from the saved paths.",
  },
  Cars: {
    title: "Select the cars to track",
    body: (
      <>
        <p>
          In <b>Track</b>, choose <b>Find cars</b> and click a thumbnail for
          each car. Try two different colors first. If a car is missing, draw a
          box around it. Use <b>Add car</b> for another box.
        </p>
        <p>
          Use <b>Rename car</b> to label each one. Check the count and duration
          on the <b>Track</b> button, then press it to start.
        </p>
      </>
    ),
    tip: "Select up to six cars. With several cars and more than five seconds of video, try Learn car appearance in Tracking settings. Track limits can exclude people and obstacles. Export results before replacing a saved run.",
  },
  Replay: {
    title: "Compare laps and driving lines",
    body: (
      <>
        <p>
          In <b>Replay</b>, select a car and click a time or <b>Best</b> in{" "}
          <b>Car records</b>. Click the path or speed chart to inspect the same
          moment in the video.
        </p>
        <p>
          Under <b>Overhead</b>, choose <b>Speed</b> to see where the car is
          fastest or <b>Trend</b> to see where it speeds up and slows down.
          Switch between <b>km/h</b> and <b>mph</b> in <b>Overlays</b>.
          Choose <b>Full session</b> to leave a lap.
        </p>
      </>
    ),
    tip: "Speed goes from red through yellow and blue to green. In Trend, green means accelerating, cyan means steady and red means slowing. Gray marks missing data. The G meter shows acceleration above center, braking below and turns to either side. Camera trails fade over 1.2 seconds. Turn on All car trails in Overlays to compare cars. Check identities after close passes. If Studio loses a car, pause when it returns and open Frame data to reselect it. Est. marks an estimated crossing. Save times with Laps CSV or use Export for frame data.",
  },
};

export function useGuide() {
  const [open, setOpen] = useState(false);
  const [following, setFollowing] = useState(false);
  return {
    open,
    following,
    show: () => setOpen(true),
    close: () => setOpen(false),
    start() {
      setFollowing(true);
      setOpen(false);
    },
    stop() {
      setFollowing(false);
      setOpen(false);
    },
  };
}

type Guide = ReturnType<typeof useGuide>;

export function QuickGuide({
  guide,
  initial,
  choose,
}: {
  guide: Guide;
  initial: Step;
  choose?: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const page = useRef<HTMLDivElement>(null);
  const [current, setCurrent] = useState(initial);

  function go(step: Step, behavior: ScrollBehavior = "auto") {
    const section = page.current!.children[steps.indexOf(step)] as HTMLElement;
    page.current!.scrollTo({ top: section.offsetTop, behavior });
  }
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    go(initial, "instant");
    return () => el.close();
  }, []);

  // Highlight the step being read. The last one may be too short to reach the top.
  function follow() {
    const { children, scrollTop, clientHeight, scrollHeight } = page.current!;
    let index = steps.length - 1;
    if (scrollTop + clientHeight < scrollHeight - 2)
      while (
        index > 0 &&
        (children[index] as HTMLElement).offsetTop > scrollTop + clientHeight / 3
      )
        index--;
    setCurrent(steps[index]);
  }

  return (
    <dialog
      className="guide tour"
      ref={dialog}
      aria-labelledby="tour-title"
      onCancel={guide.close}
      onClick={(e) => {
        if (e.target === dialog.current) guide.close();
      }}
    >
      <div className="tour-body">
        <header>
          <div className="line">
            <h2 id="tour-title">
              <BookOpen size={20} /> Quick guide
            </h2>
            <button
              className="icon-btn"
              aria-label="Close guide"
              onClick={guide.close}
            >
              <X size={19} />
            </button>
          </div>
          <nav aria-label="Guide steps">
            {steps.map((name, i) => (
              <button
                key={name}
                aria-current={current === name ? "step" : undefined}
                onClick={() => go(name)}
              >
                <span>{i + 1}</span>
                {name}
              </button>
            ))}
          </nav>
        </header>
        <div className="tour-page" ref={page} onScroll={follow} tabIndex={-1}>
          {steps.map((step, i) => (
            <section key={step} aria-labelledby={"tour-" + step}>
              <TrackExample step={step} />
              <div>
                <h3 id={"tour-" + step}>
                  <small>{i + 1}</small>
                  {lessons[step].title}
                </h3>
                {lessons[step].body}
                <details>
                  <summary>
                    {step === "Scale"
                      ? "What if Studio cannot find a grid?"
                      : "More tips"}
                  </summary>
                  <p>{lessons[step].tip}</p>
                </details>
              </div>
            </section>
          ))}
        </div>
        <footer>
          <button
            className="cta"
            onClick={() => {
              guide.start();
              choose?.();
            }}
          >
            {choose ? (
              <>
                <Upload size={16} />
                Import and follow along
              </>
            ) : (
              <>
                {guide.following ? "Back to my video" : "Guide me on my video"}
                <ArrowRight size={16} />
              </>
            )}
          </button>
        </footer>
      </div>
    </dialog>
  );
}

export function SessionGuide({
  guide,
  progress,
  locked,
  grid,
  finish,
  track,
}: {
  guide: Guide;
  progress: Progress;
  locked: boolean;
  grid: () => void;
  finish: () => void;
  track: () => void;
}) {
  const [keepFull, setKeepFull] = useState(false);
  const hint = nextHint(progress, keepFull);
  const actions = { range: () => setKeepFull(true), grid, finish, track };

  return (
    <>
      {guide.following && (
        <aside className="tour-hint" aria-label="Guided steps">
          <button
            className="tour-step"
            onClick={guide.show}
            title="Show illustrated instructions"
          >
            <BookOpen size={16} />
            {steps.indexOf(hint.step) + 1} / {steps.length} · {hint.step}
          </button>
          <p role="status">{hint.text}</p>
          {hint.action && (
            <button
              className="tour-action"
              disabled={locked}
              onClick={actions[hint.action]}
            >
              {hint.label}
              <ChevronRight size={15} />
            </button>
          )}
          <button
            className="icon-btn"
            aria-label="Stop guide"
            title="Stop guide"
            onClick={guide.stop}
          >
            <X size={17} />
          </button>
        </aside>
      )}
      {guide.open && <QuickGuide guide={guide} initial={hint.step} />}
    </>
  );
}
