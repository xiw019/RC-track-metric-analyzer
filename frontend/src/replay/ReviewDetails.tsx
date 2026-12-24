import { lazy, Suspense, useMemo, useState, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import type { RecordingPlayback } from "./useRecordingPlayback";
import type { Result, ResultCar } from "../types";
import { fastest } from "./records";
import RaceCharts from "./RaceCharts";
import BirdView from "./BirdView";
import LapTiming from "./LapTiming";

import {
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
  playback: Pick<RecordingPlayback,
    "frame" | "seek" | "selectedLap" | "selectLap" | "focusCar" | "showLap" | "inspectLap"
  >;
  fps: number;
  locked: boolean;
  openFinish: () => void;
  showFrame: () => void;
  onCalibrate: () => void;
};
export default function ReviewDetails({
  result,
  focus,
  playback,
  fps,
  locked,
  openFinish,
  showFrame,
  onCalibrate,
}: Props) {
  const { frame, seek, selectedLap, selectLap, focusCar, showLap, inspectLap } = playback;
  const fastestLap = useMemo(() => fastest(focus), [focus]);
  const shownLap = selectedLap ?? fastestLap;
  const shownRef = shownLap ? { car: focus.id, lap: shownLap.lap_number } : undefined;
  const compare = useMemo(
    () => defaultComparison(result.cars, shownRef),
    [result.cars, shownRef?.car, shownRef?.lap],
  );
  const marks = useMemo<Marks | undefined>(() => {
    const { bird, chrono } = result;
    const a = trace(chrono, shownRef),
      b = trace(chrono, compare);
    if (!bird || !chrono?.path || !a || !b) return undefined;
    const toOverhead = floorToOverhead(bird);
    return {
      line: chrono.path.map(toOverhead),
      colors: gainColors(a, b),
      dots: a.brakes.map((x) => toOverhead(x.world)),
    };
  }, [result, shownRef?.car, shownRef?.lap, compare]);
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
          personalBest={fastestLap}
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
