import { useEffect, useState, type ReactNode } from "react";
import {
  Check,
  ChevronRight,
  Flag,
  LoaderCircle,
  MousePointerSquareDashed,
  Plus,
  ScanSearch,
  X,
} from "lucide-react";
import type { BirdProjection, Car, Video } from "../types";
import { carColor } from "../replay/paths";
import { cropForCar, type Suggestion } from "../analysis/selection";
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

type Pick = { suggestion?: Suggestion; car?: Car };

export function CarPicker({
  video,
  frame,
  imageFrame,
  cars,
  suggestions,
  matches,
  finding,
  scanned,
  canFind,
  onFind,
  pick,
  focus,
  rename,
  remove,
  range,
  footer,
}: {
  video: Video;
  frame: number;
  imageFrame: number;
  cars: Car[];
  suggestions: Suggestion[];
  matches: (Car | undefined)[];
  finding: boolean;
  scanned: boolean;
  canFind: boolean;
  onFind: () => void;
  pick: (s: Suggestion) => void;
  focus: (id: number) => void;
  rename: (id: number, name: string) => void;
  remove: (id: number) => void;
  range: ReactNode;
  footer: ReactNode;
}) {
  const picks: Pick[] = [
    ...cars.map((car) => ({ car, suggestion: suggestions.find((_, i) => matches[i]?.id === car.id) })),
    ...suggestions.filter((_, i) => !matches[i]).map((suggestion) => ({ suggestion })),
  ];
  const found = suggestions.length;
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
      <div className="cp-cards" role="group" aria-label="Cars" aria-busy={finding}>
        {picks.map(({ car, suggestion }, i) => (
          <CarCard
            key={car ? "car" + car.id : "s" + i}
            video={video}
            image={"/api/videos/" + video.id + "/frames/" + (car ? imageFrame : frame)}
            bbox={(car ?? suggestion)!.bbox}
            car={car}
            onPick={() => suggestion && pick(suggestion)}
            onFocus={() => car && focus(car.id)}
            rename={(name) => car && rename(car.id, name)}
            remove={() => car && remove(car.id)}
          />
        ))}
      </div>
      {!finding && (
        <div className="cp-hint">
          <MousePointerSquareDashed size={16} />
          <span>
            {found || cars.length
              ? "Missing a car? Draw a box around it in the video."
              : scanned
                ? "No cars found on this frame. Try another frame, or draw a box around each car."
                : "Draw a box around each car in the video, or click its centre."}
          </span>
          {canFind && (
            <button type="button" className="text-btn" onClick={onFind}>
              <ScanSearch size={15} /> {found ? "Look again" : "Find cars"}
            </button>
          )}
        </div>
      )}
      <div className="cp-range" inert={finding}>
        <h3>How much of the video?</h3>
        {range}
      </div>
      <div className="flex-end" inert={finding}>{footer}</div>
    </aside>
  );
}

function CarCard({
  video,
  image,
  bbox,
  car,
  onPick,
  onFocus,
  rename,
  remove,
}: {
  video: Video;
  image: string;
  bbox: Car["bbox"];
  car?: Car;
  onPick: () => void;
  onFocus: () => void;
  rename: (name: string) => void;
  remove: () => void;
}) {
  const [name, setName] = useState(car?.name ?? "");
  useEffect(() => setName(car?.name ?? ""), [car?.name]);
  const thumb = (
    <svg viewBox={cropForCar(bbox, video.width, video.height)} aria-hidden="true">
      <image href={image} width={video.width} height={video.height} />
    </svg>
  );
  if (!car)
    return (
      <button type="button" className="cp-card" onClick={onPick}>
        {thumb}
        <span className="cp-follow">
          <Plus size={14} /> Follow this car
        </span>
      </button>
    );
  return (
    <div className="cp-card" data-picked style={{ borderColor: carColor(car.id) }} onClick={onFocus}>
      {thumb}
      <b className="cp-badge" style={{ background: carColor(car.id) }}>{car.id}</b>
      <button type="button" className="cp-remove" aria-label={"Stop following " + car.name} onClick={(e) => { e.stopPropagation(); remove(); }}>
        <X size={14} />
      </button>
      <input
        aria-label={"Name of car " + car.id}
        value={name}
        maxLength={40}
        onChange={(e) => setName(e.target.value)}
        onBlur={() => {
          const next = name.trim();
          if (next && next !== car.name) rename(next);
          else setName(car.name);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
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
        <p className="muted">You can add it in Track Metric once the cars are followed.</p>
      )}
      <p className="muted">
        You can skip this and add it later. Studio works out the laps without following the cars again.
      </p>
    </aside>
  );
}
