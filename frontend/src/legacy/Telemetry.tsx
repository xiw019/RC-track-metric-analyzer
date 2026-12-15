import { useMemo } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import type { ResultCar, Sample } from "../types";
import "./telemetry.css";

type Props = {
  car: ResultCar;
  frame: number;
  fps: number;
  seek: (frame: number) => void;
};

const value = (v?: number | null, digits = 1) =>
  v != null && Number.isFinite(v) ? v.toFixed(digits) : "—";

function state(s: Sample) {
  if (!s.observed) return s.state === "candidate" ? "跟踪候选" : "预测";
  if (s.state === "initialized") return "起点";
  return s.state === "reacquired" ? "重新捕获" : "已观测";
}

function coordinates(label: string, x?: number, y?: number, digits = 1) {
  return (
    <div className="tm-coords">
      <span>{label}</span>
      <span>
        <small>X</small>
        {value(x, digits)}
      </span>
      <span>
        <small>Y</small>
        {value(y, digits)}
      </span>
    </div>
  );
}

function summarize(samples: Sample[]) {
  const gaps: { start: number; end: number }[] = [];
  let missing = 0;
  let candidates = 0;
  for (const s of samples) {
    if (s.observed) continue;
    missing++;
    if (s.recovery) candidates++;
    const last = gaps.at(-1);
    if (last?.end === s.frame - 1) last.end = s.frame;
    else gaps.push({ start: s.frame, end: s.frame });
  }
  return { gaps, missing, candidates };
}

export default function Telemetry({ car, frame, fps, seek }: Props) {
  const { samples } = car;
  const { gaps, missing, candidates } = useMemo(
    () => summarize(samples),
    [samples],
  );
  // A tracking job produces consecutive samples starting at the selected frame.
  const index = frame - (samples[0]?.frame ?? 0);
  const current = samples[index];
  const match = current?.observed ? undefined : current?.recovery;
  const first = Math.max(0, Math.min(index - 2, samples.length - 5));
  const next = gaps.findIndex((g) => g.start > frame);
  const previous = (next === -1 ? gaps.length : next) - 1;
  const inside = previous >= 0 && gaps[previous].end >= frame;
  const prevGap = gaps[inside ? previous - 1 : previous];
  const nextGap = gaps[next];

  return (
    <section className="rc-telemetry" aria-label={car.name + " 逐帧数据"}>
      <div className="tm-top">
        <h3>逐帧数据</h3>
        <span>F{frame}</span>
        <span>{value(frame / fps, 3)} s</span>
      </div>
      <div className="tm-speed" aria-label="车速与跟踪状态">
        <strong>{value(current?.observed ? current.speed : null)}</strong>
        <span>km/h</span>
        <span className={current?.observed ? "tm-observed" : ""}>
          {current ? state(current) : "跟踪范围外"}
          {current && !current.observed && " · 未确认"}
        </span>
      </div>
      {coordinates("跟踪中心 · px", current?.x, current?.y)}
      {coordinates("地面投影 · m", current?.world?.[0], current?.world?.[1], 2)}

      {match ? (
        <div className="tm-summary tm-candidate">
          <div>
            <strong>RF-DETR 候选</strong>
            <span>置信度 {value(match.score * 100)}%</span>
          </div>
          {coordinates("候选中心 · px", match.x, match.y)}
        </div>
      ) : (
        <div className="tm-summary">
          <div>
            <strong>观测覆盖率</strong>
            <span>{value(car.stats.observed_fraction * 100)}%</span>
          </div>
          <div>
            <span>缺失 {missing} 帧</span>
            <span>RF-DETR 候选 {candidates} 帧</span>
          </div>
        </div>
      )}

      <div className="tm-gaps">
        <strong>跟踪缺口</strong>
        <span>
          {inside ? previous + 1 + " / " : ""}
          {gaps.length} 段
        </span>
        <button
          type="button"
          aria-label="上一段跟踪缺口"
          disabled={!prevGap}
          onClick={() => prevGap && seek(prevGap.start)}
        >
          <ChevronLeft size={15} />
          上一段
        </button>
        <button
          type="button"
          aria-label="下一段跟踪缺口"
          disabled={!nextGap}
          onClick={() => nextGap && seek(nextGap.start)}
        >
          下一段
          <ChevronRight size={15} />
        </button>
      </div>
      <div className="tm-row tm-labels">
        <span>帧</span>
        <span>跟踪状态</span>
        <span>RF-DETR</span>
        <span>km/h</span>
      </div>
      {samples.slice(first, first + 5).map((s) => (
        <button
          key={s.frame}
          type="button"
          className="tm-row"
          aria-current={s.frame === frame ? "true" : undefined}
          onClick={() => seek(s.frame)}
        >
          <span>F{s.frame}</span>
          <span className={s.observed ? "tm-observed" : ""}>{state(s)}</span>
          <span className={s.recovery ? "tm-score" : ""}>
            {s.recovery ? value(s.recovery.score * 100) + "%" : "—"}
          </span>
          <span>{value(s.observed ? s.speed : null)}</span>
        </button>
      ))}
    </section>
  );
}
