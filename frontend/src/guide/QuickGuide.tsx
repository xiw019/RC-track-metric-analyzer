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
          Choose <b>Choose a race video</b> or drop a file on Studio. Studio
          starts looking for the track straight away.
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
          Studio finds the seams between 50 cm tiles by itself and shows your
          track from above. Check that the grid sits on the tiles, even at the
          far end of the track, then choose <b>Looks right, choose cars</b>.
        </p>
        <p>
          If something looks off, choose <b>Adjust the grid</b> and drag a
          misplaced dot to where two seams meet. Studio uses the tile size to
          measure distance and speed.
        </p>
      </>
    ),
    tip: "No tiles found? Studio asks for help. Mark four tile corners. Mark the top left, top right, bottom right and bottom left of a rectangle. Enter the tile counts across and down. Choose Find seams from corners for extra points or save the four corners. On other surfaces, choose Custom size and enter measurements in meters.",
  },
  Finish: {
    title: "Draw across one lane",
    body: (
      <>
        <p>
          While the cars are being followed, choose <b>Place the line</b>. On
          the overhead map, drag from one edge of the lane to the other. Pick
          a straight each car passes once per lap.
        </p>
        <p>
          Adjust A and B, then choose <b>Save finish line</b>. A lap needs two
          crossings in the same direction.
        </p>
      </>
    ),
    tip: "Keep the line clear of neighboring lanes. You can time laps on a fixed camera image without a scale. In Replay, choose Track, then Move the finish line, to update every car’s times from the saved paths.",
  },
  Cars: {
    title: "Choose the cars to follow",
    body: (
      <>
        <p>
          In <b>Cars</b>, Studio looks for the cars by itself. Choose{" "}
          <b>Follow this car</b> for yours and any rivals, and type a name on
          each card. If a car is missing, draw a box around it in the video.
        </p>
        <p>
          Under <b>How much of the video?</b> keep the whole video or pick a
          part, then choose <b>Follow</b> to start.
        </p>
      </>
    ),
    tip: "Select up to six cars. With several cars that look alike, keep Tell similar cars apart on in Settings. Track limits can exclude people and obstacles. Export results before replacing a saved run.",
  },
  Replay: {
    title: "Find where your lap time goes",
    body: (
      <>
        <p>
          The top of <b>Replay</b> shows the best lap, its three sectors and
          the comparison lap. Pick a sector to pause at its start. On the map, blue is where you gain time
          and amber is where you lose it. White diamonds mark where the car
          started braking.
        </p>
        <p>
          Below the video, <b>Laps</b> ranks every car. Pick a bar to replay a
          lap. Drag across the <b>Compare</b> chart to inspect both speeds
          at the same point. In <b>Consistency</b>, pick a sector of the ideal
          lap to see the original run.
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
