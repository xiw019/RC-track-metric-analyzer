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
    title: "Film three passes of the finish line",
    body: (
      <>
        <p>
          Mount your phone sideways on a tripod. Tilt it down until you can see
          every turn, the tile seams and a clear stretch of straight track.
        </p>
        <p>
          Keep the camera still. Film one car passing that straight three times
          so you have two laps to compare. Drop the clip into Studio or select
          <b> Choose a race video</b>.
        </p>
      </>
    ),
    question: "Can I use a longer recording?",
    tip: "Yes. Import a file up to 512 MB. In Cars, pause at a clear starting frame and choose 30 s under Analysis range. Extend the range if the car needs more time for three passes.",
  },
  Scale: {
    title: "Check a tile near you and one far away",
    body: (
      <>
        <p>
          Try the drawing. Drag the blue ring onto the amber cross and select
          <b> Overhead</b>. The highlighted tile becomes a square. This practice
          leaves your video untouched.
        </p>
        <p>
          In <b>Track</b>, let <b>RCP Tile Detection</b> calibrate the track. Check the grid at both ends of the circuit.
          Each square should cover one 50 cm tile. Choose <b>Looks right, choose cars</b>
          {" "}or use <b>Adjust the grid</b> to move a point onto a seam crossing.
        </p>
      </>
    ),
    question: "What if Studio cannot find a grid?",
    tip: "Mark four corners of a rectangle clockwise from the top left. For four tiles across and three down, enter 4 and 3, then choose Map my track. For a measured rectangle, choose Enter a size and use meters. Skip, laps only keeps timing available without speed.",
  },
  Cars: {
    title: "Follow two cars in a short clip",
    body: (
      <>
        <p>
          In <b>Cars</b>, set the interval before picking cars. Press <kbd>I</kbd>
          {" "}when both cars are visible and <kbd>O</kbd> at the end.
          Use <b>Preview range</b> to check the clip.
        </p>
        <p>
          In this example, pick <b>Follow this car</b> for White and Red.
          Leave the car in the dashed box out. Type a name on each selected
          card, then choose <b>Follow 2 cars</b>.
        </p>
      </>
    ),
    question: "What if my car has no card?",
    tip: "Choose Add manually and draw a tight box around the car. Keep drawing to add more cars, up to six. To adjust an existing box, select the pencil on that car’s card. Moving the start clears your selection.",
  },
  Finish: {
    title: "Draw the line across one lane",
    body: (
      <>
        <p>
          With a map, choose <b>Place the line</b> while tracking runs.
          If you skipped the scale or tracking has finished, open <b>Track</b>
          {" "}in <b>Track Metric</b> and choose <b>Move the finish line</b>.
        </p>
        <p>
          Drag from A to B on a clear straight. Stop at the opposite edge
          of the same lane. Choose <b>Save finish line</b>. Two crossings in
          the same direction give you one timed lap.
        </p>
      </>
    ),
    question: "Why does a lap say Est.?",
    tip: "The car disappeared at a crossing. Move the line away from bridges and other obstructions, then save it. Studio recalculates all laps from the saved paths. If a lap is missing, check that both crossings fall inside your interval.",
  },
  "Track Metric": {
    title: "Find the turn that cost you time",
    body: (
      <>
        <p>
          Try <b>Straight</b> and <b>Hairpin</b> in the example. Drag across
          the speed chart to see where the car slows down. A low point
          on the chart lines up with a red stretch on the map.
        </p>
        <p>
          <b>Bird’s Eye View</b> shows speed on the lap you are watching.
          In <b>Simulated Track</b>, green shows acceleration, cyan means
          steady speed and red shows deceleration on your fastest lap.
          Coasting and turning can also slow the car. Pick a lap under
          <b> Laps</b> to replay it on both maps. Dashed lines show estimated
          positions during brief gaps. Click either line to inspect that frame. Choose a rival under
          <b> Compared with</b>. With a map, drag across <b>Compare</b> and choose
          <b> Show frame</b> to see the corner. A gap of <b>+0.158 s</b>
          {" "}means your lap is 0.158 seconds slower at that point.
        </p>
      </>
    ),
    question: "Why does the map change colors?",
    tip: "Read the legend. Speed runs from red through yellow and blue to green. With two comparable laps, blue marks where you gain time and amber where you lose it. White diamonds mark braking points. Open Consistency and choose a sector of the ideal lap to see its source.",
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
            <section key={step} aria-labelledby={"tour-" + i}>
              <TrackExample step={step} />
              <div>
                <h3 id={"tour-" + i}>
                  <small>{i + 1}</small>
                  {lessons[step].title}
                </h3>
                {lessons[step].body}
                <details>
                  <summary>{lessons[step].question}</summary>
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
