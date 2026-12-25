import type { ReactNode } from "react";
import {
  Check,
  ChevronRight,
  Flag,
  LoaderCircle,
  Pencil,
  Plus,
  RotateCcw,
  ScanSearch,
  X,
} from "lucide-react";
import type { BirdProjection, Car, Video } from "../types";
import { carColor } from "../replay/paths";
import { cropForCar, maxCars, type Suggestion } from "../analysis/selection";
import type { useCarDetection } from "../analysis/useCarDetection";
import type { RangeEditor } from "../analysis/AnalysisRange";
import RangePresets from "../analysis/RangePresets";
import "./flow.css";

export function FlowHead({
  title,
  sub,
  children,
}: {
  title: string;
  sub: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="flow-head">
      <div>
        <h1>{title}</h1>
        <p>{sub}</p>
      </div>
      {children}
    </div>
  );
}

export function Milestones({ items }: { items: [string, "done" | "now" | "wait"][] }) {
  return (
    <ol className="milestones">
      {items.map(([name, state]) => (
        <li key={name} data-state={state}>
          <i>{state === "done" ? <Check size={13} strokeWidth={3} /> : state === "now" ? <LoaderCircle className="spin" size={13} /> : null}</i>
          {name}
        </li>
      ))}
    </ol>
  );
}

export function TrackFromAbove({
  view,
  waiting,
  note,
  children,
}: {
  view?: BirdProjection | null;
  waiting: string;
  note?: string;
  children?: ReactNode;
}) {
  return (
    <section className="pane track-above" aria-label="Track from above">
      <header>
        <h2>Track from above</h2>
        {note && <small>{note}</small>}
      </header>
      <div className="ta-frame">
        {view ? (
          <div className="ta-image" style={{ aspectRatio: `${view.width} / ${view.height}` }}>
            <img src={view.image} alt="Your track seen from above" />
            {view.finish.length === 2 && (
              <svg viewBox={`0 0 ${view.width} ${view.height}`} aria-hidden="true">
                <path
                  d={`M${view.finish[0].join(" ")}L${view.finish[1].join(" ")}`}
                  stroke="#ffbd5b"
                  strokeWidth={Math.max(3, view.width / 260)}
                  strokeDasharray={`${view.width / 120} ${view.width / 120}`}
                />
              </svg>
            )}
            {children}
          </div>
        ) : (
          <p className="ta-wait">{waiting}</p>
        )}
      </div>
    </section>
  );
}

export function CarPicker({
  video,
  frame,
  cars,
  picker,
  pick,
  focus,
  redraw,
  rename,
  remove,
  range,
  setNotice,
  restore,
  mapTrack,
  repair,
}: {
  video: Video;
  frame: number;
  cars: Car[];
  picker: ReturnType<typeof useCarDetection>["picker"];
  pick: (s: Suggestion) => void;
  focus: (id: number) => void;
  redraw: (id: number) => void;
  rename: (id: number, name: string) => void;
  remove: (id: number) => void;
  range: RangeEditor;
  setNotice: (message: string) => void;
  restore?: () => void;
  mapTrack?: () => void;
  repair?: ReactNode;
}) {
  const { available, found, finding, pending, findCars } = picker;
  function thumbnail(bbox: Car["bbox"], at: number) {
    return (
      <svg viewBox={cropForCar(bbox, video.width, video.height)} aria-hidden="true">
        <image href={"/api/videos/" + video.id + "/frames/" + at} width={video.width} height={video.height} />
      </svg>
    );
  }
  return (
    <aside className="pane car-picker" aria-label="Choose cars">
      {finding && (
        <div className="cp-busy" role="status">
          <ScanSearch size={18} aria-hidden="true" />
          <strong>Finding cars</strong>
          <span>Frame {frame}</span>
          <div role="progressbar" aria-label="Car detection" />
        </div>
      )}
      {!finding && (
        <div className="cp-hint">
          <span role="status">
            {cars.length} of {maxCars} selected
            {found !== undefined && (found ? ` · ${found} detected` : !cars.length && " · No cars detected")}
          </span>
          {findCars && (
            <button type="button" className="text-btn" onClick={findCars}>
              <ScanSearch size={15} /> {found ? "Look again" : "Find cars"}
            </button>
          )}
        </div>
      )}
      <div className="cp-cards" role="group" aria-label="Cars" aria-busy={pending}>
        {cars.map((car) => (
          <CarCard
            key={car.id}
            car={car}
            thumb={thumbnail(car.bbox, range.start)}
            onFocus={() => focus(car.id)}
            onRedraw={() => redraw(car.id)}
            rename={(name) => rename(car.id, name)}
            remove={() => remove(car.id)}
          />
        ))}
        {available.map((suggestion, i) => suggestion && (
          <button
            key={i}
            type="button"
            className="cp-card"
            disabled={pending || cars.length >= maxCars}
            onClick={() => pick(suggestion)}
          >
            {thumbnail(suggestion.bbox, frame)}
            <b className="cp-suggestion">#{i + 1}</b>
            <span className="cp-follow">
              <Plus size={14} /> Follow this car
            </span>
          </button>
        ))}
      </div>
      <div className="cp-range" inert={pending}>
        <h3>How much of the video?</h3>
        <RangePresets range={range} fps={video.fps} setNotice={setNotice} />
      </div>
      {repair}
      <div className="flex-end" inert={pending}>
        {restore && !cars.length && (
          <button type="button" className="text-btn" onClick={restore}>
            <RotateCcw size={14} />
            Use the cars from last time
          </button>
        )}
        {mapTrack && (
          <p className="muted">
            Without the floor grid you get lap times but no speed.{" "}
            <button type="button" className="text-btn inline" onClick={mapTrack}>
              Map the track
            </button>
          </p>
        )}
      </div>
    </aside>
  );
}

function CarCard({
  car,
  thumb,
  onFocus,
  onRedraw,
  rename,
  remove,
}: {
  car: Car;
  thumb: ReactNode;
  onFocus: () => void;
  onRedraw: () => void;
  rename: (name: string) => void;
  remove: () => void;
}) {
  return (
    <div className="cp-card" data-picked style={{ borderColor: carColor(car.id) }} onClick={onFocus}>
      {thumb}
      <b className="cp-badge" style={{ background: carColor(car.id) }}>{car.id}</b>
      <button type="button" className="cp-redraw" aria-label={"Redraw box for " + car.name}
        title={"Redraw box for " + car.name} onClick={(e) => { e.stopPropagation(); onRedraw(); }}>
        <Pencil size={13} />
      </button>
      <button type="button" className="cp-remove" aria-label={"Stop following " + car.name} onClick={(e) => { e.stopPropagation(); remove(); }}>
        <X size={14} />
      </button>
      <input
        aria-label={"Name of car " + car.id}
        onClick={(event) => event.stopPropagation()}
        key={car.name}
        defaultValue={car.name}
        maxLength={40}
        onBlur={({ currentTarget }) => {
          const next = currentTarget.value.trim();
          if (next && next !== car.name) rename(next);
          else currentTarget.value = car.name;
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
        }}
      />
    </div>
  );
}

export function FinishWhileTracking({
  hasLine,
  canPlace,
  onPlace,
}: {
  hasLine: boolean;
  canPlace: boolean;
  onPlace: () => void;
}) {
  return (
    <aside className="pane finish-card">
      <h2>
        <Flag size={18} /> {hasLine ? "Finish line set" : "While you wait, set the finish line"}
      </h2>
      <p>
        {hasLine
          ? "Laps are timed each time a car crosses it."
          : "Drag across one lane where every car passes once per lap. This is what starts and stops your lap times."}
      </p>
      {canPlace ? (
        <button type="button" className={hasLine ? "text-btn" : "cta"} onClick={onPlace}>
          {hasLine ? "Move it" : "Place the line"} <ChevronRight size={15} />
        </button>
      ) : (
        <p className="muted">You can add it in Run analysis once the cars are followed.</p>
      )}
      <p className="muted">
        You can skip this and add it later. Studio works out the laps without following the cars again.
      </p>
    </aside>
  );
}
