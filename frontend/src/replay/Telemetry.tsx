import { memo } from "react";
import { ChevronDown, Flag, Gauge, Route, Timer } from "lucide-react";
import type { ResultCar } from "../types";
import { carColor } from "./paths";
import { useReplayDisplay } from "./ReplayDisplay";
import { displaySpeed } from "./speedColors";

export const reading = (value?: number | null, digits = 1) =>
  value == null ? "—" : value.toFixed(digits);

export function TelemetryCar({ cars, car, onCar }: {
  cars: ResultCar[];
  car: ResultCar;
  onCar: (id: number) => void;
}) {
  return (
    <div className="car-choose">
      <i style={{ background: carColor(car.id) }} />
      <select
        aria-label="Select car for telemetry"
        title={car.name}
        value={car.id}
        onChange={(e) => onCar(+e.target.value)}
      >
        {cars.map((c) => <option translate="no" key={c.id} value={c.id}>{c.name}</option>)}
      </select>
      <ChevronDown size={14} />
    </div>
  );
}

// These totals change with the car or unit, not the playhead.
export const TelemetryMetrics = memo(function TelemetryMetrics({
  car, offline = false,
}: { car: ResultCar; offline?: boolean }) {
  const { unit } = useReplayDisplay();
  const { stats, laps } = car;
  const metric = (label: string, Icon: typeof Timer, value: string, suffix?: string) => (
    <div>
      <span>{!offline && <Icon size={14} />}{label}</span>
      <strong>{value}</strong>{suffix && <> <small>{suffix}</small></>}
    </div>
  );
  const distance = metric("Distance", Route, reading(stats.measured_distance, 2), "m");
  return (
    <div className="metrics">
      {offline && distance}
      {metric("Avg. speed", Timer, reading(displaySpeed(stats.average_speed, unit)), unit)}
      {metric("Top speed", Gauge, reading(displaySpeed(stats.top_speed, unit)), unit)}
      {!offline && distance}
      {metric("Full laps", Flag, String(laps.length))}
    </div>
  );
});

export function TrackingCoverage({ car, bar = false }: { car: ResultCar; bar?: boolean }) {
  const coverage = reading(100 * car.stats.observed_fraction) + "%";
  return (
    <>
      <div className="line">
        <b>Tracking coverage</b>
        <strong>{coverage}</strong>
      </div>
      {bar && <div className="coverage"><div style={{ width: coverage }} /></div>}
    </>
  );
}
