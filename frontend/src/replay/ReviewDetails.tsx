import { lazy, Suspense, useMemo, useState, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import type { Result } from "../types";
import RaceCharts from "./RaceCharts";
import BirdView from "./BirdView";
import LapTiming from "./LapTiming";
import type { Lap, ResultCar } from "../types";

import {
  bestLap,
  defaultComparison,
  floorToOverhead,
  gainColors,
  trace,
} from "./chrono";
import type { Marks } from "./BirdView";

const MapTools = lazy(() => import("./MapTools"));
const RaceTabs = lazy(() => import("./RaceTabs"));

function SessionDetails({
  children,
  title,
  description,
}: {
  children: ReactNode;
  title: string;
  description: string;
}) {
  const [expanded, setExpanded] = useState(false);
  const content = (
    <Suspense fallback={<p>Loading session…</p>}>{children}</Suspense>
  );
  return (
    <details
      className="more-data"
      open={expanded}
      onToggle={(e) => setExpanded(e.currentTarget.open)}
    >
      <summary>
        <ChevronRight size={16} /> {title} <small>{description}</small>
      </summary>
      {expanded && content}
    </details>
  );
}

type Props = {
  result: Result;
  focus: ResultCar;
  selectedLap?: Lap;
  frame: number;
  fps: number;
  locked: boolean;
  seek: (n: number) => void;
  openFinish: () => void;
  selectLap: (lap?: Lap) => void;
  focusCar: (id: number) => void;
  showLap: (car: number, lap?: Lap) => void;
  inspectLap: (lap: Lap, elapsed: number) => void;
  showFrame: () => void;
  onCalibrate: () => void;
};
export default function ReviewDetails({
  result,
  focus,
  selectedLap,
  frame,
  fps,
  locked,
  seek,
  openFinish,
  selectLap,
  focusCar,
  showLap,
  inspectLap,
  showFrame,
  onCalibrate,
}: Props) {
  const fastestLap = useMemo(() => focus && bestLap(focus), [focus]);
  const shownLap = selectedLap ?? fastestLap;
  const shownRef =
    focus && shownLap ? { car: focus.id, lap: shownLap.lap_number } : undefined;
  const compare = useMemo(
    () => (result ? defaultComparison(result.cars, shownRef) : undefined),
    [result, shownRef?.car, shownRef?.lap],
  );
  const toOverhead = useMemo(
    () => (result?.bird ? floorToOverhead(result.cars) : undefined),
    [result],
  );
  const marks = useMemo<Marks | undefined>(() => {
    const chrono = result?.chrono;
    const a = trace(chrono, shownRef),
      b = trace(chrono, compare);
    if (!toOverhead || !chrono?.path || !a || !b) return undefined;
    return {
      line: chrono.path.map((p) => toOverhead(p)),
      colors: gainColors(a, b),
      dots: a.brakes.map((x) => toOverhead(x.world)),
    };
  }, [toOverhead, result, shownRef?.car, shownRef?.lap, compare]);
  return (
    <>
      <SessionDetails
        title="Session details"
        description="Full session, standings, braking and consistency"
      >
        <RaceCharts
          lap={selectedLap}
          onLap={selectLap}
          car={focus}
          fps={fps}
          frame={frame}
          seek={seek}
          onCalibrate={locked ? undefined : onCalibrate}
        />
        <RaceTabs
          frame={frame}
          onInspect={inspectLap}
          onShowFrame={showFrame}
          result={result}
          focus={focus}
          shown={shownLap}
          compare={compare}
          onCar={focusCar}
          onLap={showLap}
        />
      </SessionDetails>
      {result.bird && (
        <SessionDetails
          title="More data"
          description="Map export, lap comparison, tracking quality, frame data"
        >
          <MapTools
            result={result}
            view={result.bird}
            car={focus}
            frame={frame}
            fps={fps}
            lap={shownLap}
            selected={selectedLap}
            seek={seek}
            onCar={focusCar}
          />
          <div className="tm-detail-map">
            <BirdView
              onFinish={locked ? undefined : openFinish}
              lap={selectedLap}
              car={focus}
              cars={result.cars}
              view={result.bird}
              fps={fps}
              frame={frame}
              seek={seek}
              marks={marks}
            />
          </div>
          <LapTiming
            car={focus}
            frame={frame}
            fps={fps}
            selected={selectedLap}
            hasFinish={result.bird.finish.length === 2}
            onSelect={selectLap}
            onFinish={openFinish}
            locked={locked}
          />
        </SessionDetails>
      )}
    </>
  );
}
