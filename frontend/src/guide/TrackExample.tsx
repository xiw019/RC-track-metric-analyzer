import type { Step } from "./flow";
import ScaleExample from "./ScaleExample";
import GuideTrack from "./GuideTrack";

export default function TrackExample({ step }: { step: Step }) {
  if (step === "Video") {
    return (
      <img
        className="tour-example tour-camera"
        src={new URL("./cameraSetup.webp", import.meta.url).href}
        width={1536}
        height={1024}
        alt="A phone mounted horizontally on a tripod records the entire circuit, including the tile seams and finish line."
      />
    );
  }
  if (step === "Scale") return <ScaleExample />;

  const box =
    step === "Cars"
      ? "0 -5 440 250"
      : step === "Finish"
        ? "42 -9 356 240"
        : "42 -2 356 276";
  return (
    <svg viewBox={box} aria-hidden="true" className="tour-example">
      <GuideTrack view={step} />
    </svg>
  );
}
