import { useEffect, useState, useRef } from "react";
import { ScanSearch } from "lucide-react";
import { api } from "../api";
import { runChoices, type Activity } from "./model";
import "./trackMatch.css";

type Point = [number, number];
type Candidate = {
  id: string;
  label: string | null;
  method: "features" | "outline";
  support: number;
  conflicts: number;
  pairs: { local: Point; mapped: Point }[];
  unmatched: Point[];
  rings: Point[][];
  finish: Point[];
  residual_mm: number;
  scale_delta: number;
};
type Result = {
  status: "unknown" | "review" | "ambiguous" | "conflict";
  token: string;
  total: number;
  has_reference: boolean;
  outdated: boolean;
  saved: boolean | null;
  candidates: Candidate[];
  outer: Point[];
  holes: Point[][];
  bird: {
    image: string;
    ppm: number;
    width: number;
    height: number;
    maskOrigin: Point;
  };
};
type Action = "confirm" | "align" | "decline" | "remember";
type Props = {
  url: string;
  captureId?: string;
  onReview?: (pending: boolean) => void;
  disabled?: boolean;
};

export function RecordingMatch({ session }: { session: Activity }) {
  const choices = runChoices(session);
  const [video, select] = useState("");
  if (!choices.length) return null;
  if (!video)
    return (
      <button onClick={() => select(choices[0].id)}>
        <ScanSearch size={15} />
        Identify track
      </button>
    );
  return (
    <section className="actRun">
      <div className="actBar">
        <label>
          Recording to identify
          <select value={video} onChange={(e) => select(e.target.value)}>
            {choices.map((c) => (
              <option key={c.id} translate="no" value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </label>
        <button onClick={() => select("")}>Close matching</button>
      </div>
      <TrackMatch
        key={video}
        url={`/track-library/matches/${session.id}/${video}`}
      />
    </section>
  );
}

export function TrackMatch({ url, captureId, disabled, onReview }: Props) {
  const live = !!captureId;
  const [result, setResult] = useState<Result>();
  const [error, setError] = useState("");
  const [written, setWritten] = useState<Action>();
  const [saving, setSaving] = useState(false);
  const [attempt, refresh] = useState(0);
  const [index, choose] = useState(0);
  const [loaded, ready] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const reviewing = result?.status === "review" && !error && !written;
  useEffect(() => {
    if (!reviewing || !onReview) return;
    onReview(true);
    return () => onReview(false);
  }, [reviewing, onReview]);
  useEffect(() => {
    const c = new AbortController();
    controller.current = c;
    setError("");
    setResult(undefined);
    choose(0);
    ready(false);
    setSaving(false);
    setWritten(undefined);
    api<Result>(url, {
      signal: c.signal,
      cache: "no-store",
      headers: captureId ? { "X-Live-Capture": captureId } : undefined,
    })
      .then((data) => {
        if (!c.signal.aborted) setResult(data);
      })
      .catch((e) => {
        if (!c.signal.aborted) setError(e.message);
      });
    return () => c.abort();
  }, [url, captureId, attempt]);
  async function decide(action: Action) {
    const signal = controller.current?.signal;
    if (!result || !signal || signal.aborted || saving) return;
    setSaving(true);
    try {
      await api(url, {
        method: "POST",
        headers: captureId ? { "X-Live-Capture": captureId } : undefined,
        body: JSON.stringify({ action, token: result.token }),
        signal,
      });
      if (!signal.aborted) {
        setWritten(action);
      }
    } catch (e) {
      if (!signal.aborted) setError((e as Error).message);
    } finally {
      if (!signal.aborted) setSaving(false);
    }
  }
  if (error)
    return (
      <p role="alert">
        <span>{error}</span>{" "}
        <button onClick={() => refresh((x) => x + 1)}>Retry</button>
      </p>
    );
  if (written)
    return (
      <strong role="status">
        {written === "remember"
          ? "Session reference saved"
          : written === "confirm" || written === "align"
            ? "Camera match confirmed"
            : "Match declined"}
      </strong>
    );
  if (!result) return <p role="status">Checking known layouts…</p>;
  if (live && !result.total) return null;
  const { bird, status, candidates } = result;
  const candidate = candidates[index];
  const [x, y] = bird.maskOrigin,
    w = bird.width / bird.ppm,
    h = bird.height / bird.ppm;
  const r = Math.max(w, h) / 130;
  const locked = disabled || saving;
  return (
    <div className="trackMatch">
      {(!live || candidate) && (
        <svg
          viewBox={[x, y, w, h].join(" ")}
          role="img"
          aria-label="Layout overlay"
        >
          <image
            href={bird.image}
            x={x}
            y={y}
            width={w}
            height={h}
            onLoad={() => ready(true)}
            onError={() => setError("Could not load the camera image.")}
          />
          {candidate?.rings.map((ring, i) => (
            <polygon key={i} points={ring.join(" ")} stroke="#4cf0a2" />
          ))}
          {[result.outer, ...result.holes].map(
            (ring, i) =>
              ring.length > 0 && (
                <polygon
                  key={i}
                  points={ring.join(" ")}
                  stroke="#53cbff"
                  strokeDasharray={r * 3}
                />
              ),
          )}
          {candidate?.pairs.map(({ local, mapped }, i) => (
            <g key={i}>
              <circle
                cx={mapped[0]}
                cy={mapped[1]}
                r={r}
                stroke="#4cf0a2"
                fill="none"
              />
              <circle cx={local[0]} cy={local[1]} r={r * 0.55} fill="#53cbff" />
            </g>
          ))}
          {candidate?.unmatched.map(([a, b], i) => (
            <circle key={i} cx={a} cy={b} r={r * 0.6} fill="#ff675e" />
          ))}
          {candidate?.finish.length === 2 && (
            <polyline points={candidate.finish.join(" ")} stroke="#ffca50" />
          )}
        </svg>
      )}
      <div>
        <strong role="status">
          {status === "review"
            ? "Possible match from another camera view"
            : status === "ambiguous"
              ? "Several alignments fit this view"
              : status === "conflict"
                ? "Layout evidence disagrees"
                : "No reliable layout match"}
        </strong>
        {result.saved != null && (
          <p>
            {result.saved
              ? "Previous match confirmed"
              : "Previous match declined"}
          </p>
        )}
        {candidate && (
          <>
            <h3>
              {candidate.label ? (
                <span translate="no">{candidate.label}</span>
              ) : (
                <span>Session reference</span>
              )}
            </h3>
            {candidates.length > 1 && (
              <label>
                Compare candidates
                <select value={index} onChange={(e) => choose(+e.target.value)}>
                  {candidates.map((c, i) => (
                    <option
                      value={i}
                      key={c.id}
                      translate={c.label ? "no" : "yes"}
                    >
                      {c.label || "Session reference"}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <dl>
              <dt>
                {candidate.method === "features"
                  ? "Matched landmarks"
                  : "Matched corners"}
              </dt>
              <dd>{candidate.support}</dd>
              <dt>Unmatched pairs</dt>
              <dd>{candidate.conflicts}</dd>
              <dt>Largest check residual</dt>
              <dd>{candidate.residual_mm} mm</dd>
              <dt>Scale difference</dt>
              <dd>{candidate.scale_delta}%</dd>
            </dl>
            <div className="matchKey">
              <span>Reference</span>
              <span>Current view</span>
              {candidate.finish.length === 2 && <span>Finish line</span>}
              {candidate.conflicts > 0 && <b>Unmatched</b>}
            </div>
            <p>
              Check the barriers and finish line. Residuals do not certify
              accuracy.
            </p>
          </>
        )}
        {status !== "review" && (
          <p>
            {live
              ? "Mark the track manually or detect again."
              : "Choose a map and align manually, or create a layout in Track library."}
          </p>
        )}
        {status === "review" && (
          <p>
            {live && candidate.finish.length === 2
              ? "Check the yellow line. Reusing it starts timing when the area is ready."
              : "Only this view will be aligned. The session map stays unchanged."}
          </p>
        )}
        <div className="matchActions">
          {status === "review" && index === 0 && (
            <button
              className="cta"
              disabled={!loaded || locked}
              onClick={() => void decide("confirm")}
            >
              {live && candidate.finish.length === 2
                ? "Confirm and use finish"
                : "Confirm match"}
            </button>
          )}
          {live &&
            status === "review" &&
            index === 0 &&
            candidate.finish.length === 2 && (
              <button
                disabled={!loaded || locked}
                onClick={() => void decide("align")}
              >
                Confirm and draw a new line
              </button>
            )}
          {candidate && index === 0 && (
            <button disabled={locked} onClick={() => void decide("decline")}>
              Decline match
            </button>
          )}
          {!live && result.outdated && (
            <p>Reference changed. Choose a new session reference.</p>
          )}
          {!live && !result.has_reference && (
            <button
              disabled={!loaded || locked}
              onClick={() => void decide("remember")}
            >
              Use as session reference
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
