import type { Step } from "./flow";
import ScaleExample from "./ScaleExample";
import GuideTrack from "./GuideTrack";

const descriptions = {
  Finish:
    "A finish line from A to B crosses a single lane on the overhead map.",
  Cars: "The white and red cars are boxed and named. A third car has a dashed box and is not selected.",
  Replay:
    "The driving line on the overhead map is colored by speed. A marker shows the same moment on the speed chart.",
};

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
  return (
    <svg
      viewBox={`0 0 440 ${step === "Replay" ? 316 : 250}`}
      role="img"
      aria-label={descriptions[step]}
      className="tour-example"
    >
      <GuideTrack view={step} />
    </svg>
  );
}
