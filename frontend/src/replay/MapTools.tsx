import { useState, useMemo } from "react";
import type { Lap, Result, ResultCar, BirdProjection } from "../types";
import { speedCeiling } from "./speedColors";
import { estimateGaps, type Estimate } from "./estimatedPath";
import { metricTrace, playbackSection } from "./metricTrace";
import MetricMap from "./MetricMap";
import { generateCircuit } from "./circuitLayer";
import "./map-tools.css";

type Props = {
  result: Result;
  view: BirdProjection;
  car: ResultCar;
  frame: number;
  fps: number;
  lap?: Lap;
  selected?: Lap;
  seek: (frame: number) => void;
  onCar: (id: number) => void;
};

function useMapTrace(
  car: ResultCar,
  gaps: Estimate[] | undefined,
  bounds?: Pick<Lap, "start_frame" | "end_frame">,
) {
  const { start_frame, end_frame } = bounds ?? {};
  return useMemo(() => {
    const range =
      start_frame !== undefined && end_frame !== undefined
        ? { start_frame, end_frame }
        : undefined;
    const points = metricTrace(car.samples, range);
    const segments = range
      ? gaps?.filter(
          (g) => g.start >= range.start_frame && g.end <= range.end_frame,
        )
      : gaps;
    return { points, segments: segments ?? [] };
  }, [car.samples, gaps, start_frame, end_frame]);
}

export default function MapTools(props: Props) {
  const { result, view, car, frame, fps, lap, selected, seek, onCar } = props;
  const [photo, setPhoto] = useState<HTMLImageElement>();
  const outer = result.calibration?.drive_mask?.outer;
  const circuit = useMemo(
    () => generateCircuit(view, outer, photo),
    [view, outer, photo],
  );
  const max = useMemo(() => speedCeiling(result.cars), [result.cars]);
  const estimates = useMemo(
    () =>
      new Map(
        result.cars.map((c) => [
          c.id,
          estimateGaps(c.samples, fps, c.stats.top_speed, view.ppm),
        ]),
      ),
    [result.cars, fps, view.ppm],
  );
  const current = playbackSection(car, frame, selected);
  const gaps = estimates.get(car.id);
  const speed = useMapTrace(car, gaps, current.bounds);
  const acceleration = useMapTrace(car, gaps, lap);
  const map = {
    estimates,
    view,
    cars: result.cars,
    car,
    frame,
    fps,
    max,
    seek,
    onCar,
  };
  return (
    <div className="map-tools">
      <MetricMap
        {...map}
        {...speed}
        photo
        lap={current.lap}
        onPhoto={setPhoto}
      />
      <MetricMap
        {...map}
        {...acceleration}
        photo={false}
        lap={lap}
        best={!selected}
        circuit={circuit}
      />
    </div>
  );
}
