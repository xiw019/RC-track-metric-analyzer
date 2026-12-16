import { useState } from "react";
import type { Step } from "./flow";
import ScaleExample from "./ScaleExample";
import GuideTrack, { chart } from "./GuideTrack";
import { practicePoints, racingLine } from "./racingLine";
import { stage } from "./tileScene";

const descriptions = {
  Finish:
    "A finish line from A to B crosses a single lane on the overhead map.",
  Cars: "The white and red cars are boxed and named. A third car has a dashed box and is not selected.",
  Replay:
    "The driving line on the overhead map is colored by speed. A marker shows the same moment on the speed chart.",
};

const { straight, hairpin } = practicePoints;
const plotHeight = 316;

function ReplayPractice() {
  const [cursor, setCursor] = useState<number>(straight);
  const speed = racingLine[cursor][2];
  const reading = speed > 0.7 ? "Fast" : speed < 0.2 ? "Slow" : "Medium";
  return (
    <div className="tour-example practice-speed" role="group" aria-label="Speed practice">
      <div className="practice-controls">
        <button type="button" aria-pressed={cursor === straight} onClick={() => setCursor(straight)}>
          Straight
        </button>
        <button type="button" aria-pressed={cursor === hairpin} onClick={() => setCursor(hairpin)}>
          Hairpin
        </button>
        <span>Example speed · <b>{reading}</b></span>
      </div>
      <div className="practice-chart">
        <svg viewBox={`0 0 ${stage.width} ${plotHeight}`} role="img" aria-label={descriptions.Replay}>
          <GuideTrack view="Replay" cursor={cursor} />
        </svg>
        <input
          type="range"
          min={0}
          max={racingLine.length - 1}
          value={cursor}
          aria-label="Explore the sample speed chart"
          aria-valuetext={`Point ${cursor + 1} of ${racingLine.length}, ${reading} speed`}
          style={{
            left: (100 * chart.left) / stage.width + "%",
            width: (100 * chart.width) / stage.width + "%",
            top: (100 * stage.height) / plotHeight + "%",
          }}
          onChange={(event) => setCursor(event.currentTarget.valueAsNumber)}
        />
      </div>
    </div>
  );
}

export default function TrackExample({ step }: { step: Step }) {
  if (step === "Video") {
    return (
      <img
        className="tour-example"
        src={new URL("./images/phone.webp", import.meta.url).href}
        width={1320}
        height={750}
        alt="A phone mounted horizontally on a tripod records the entire circuit, including the floor tiles and finish line."
      />
    );
  }
  if (step === "Scale") return <ScaleExample />;
  if (step === "Track Metric") return <ReplayPractice />;
  return (
    <svg
      viewBox={`0 0 ${stage.width} ${stage.height}`}
      role="img"
      aria-label={descriptions[step]}
      className="tour-example"
    >
      <GuideTrack view={step} />
    </svg>
  );
}
