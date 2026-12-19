import { useEffect, useState } from "react";
import { api } from "../api";
import type { BirdProjection } from "../types";
import { Boundary, extent, metricPoint, type Revision } from "./MetricMap";
import { runChoices, type Activity } from "./model";

type Pair = { local: number[]; target: number[] };
type Fit = {
  angle_rad: number;
  translation_m: number[];
  scale_ratio: number;
  fit_errors_m: number[];
  check_errors_m: number[];
};
type RecordData = {
  method?: string;
  id: string;
  anchors: Pair[];
  checks: Pair[];
  alignment: Fit;
};
type View = {
  bird: BirdProjection & { maskOrigin: number[] };
  source_key: string;
  stale: boolean;
  previous_id: string | null;
  saved: RecordData | null;
};
type Props = {
  session: Activity;
  revision: Revision;
  act: (job: () => Promise<void>) => Promise<void>;
};

export default function CameraAlignment({ session, revision, act }: Props) {
  const choices = runChoices(session);
  const [video, setVideo] = useState("");
  if (!choices.length) return null;
  if (!video)
    return (
      <div>
        <button onClick={() => setVideo(choices[0].id)}>Align camera</button>
      </div>
    );
  const url =
    "/track-library/registrations/" +
    [session.id, revision.id, video].join("/");
  return (
    <section className="actRun">
      <div className="actBar">
        <label>
          Camera source
          <select value={video} onChange={(e) => setVideo(e.target.value)}>
            {choices.map((choice) => (
              <option key={choice.id} value={choice.id} translate="no">
                {choice.name}
              </option>
            ))}
          </select>
        </label>
        <button onClick={() => setVideo("")}>Close alignment</button>
      </div>
      <CameraView key={url} url={url} revision={revision} act={act} />
    </section>
  );
}

type CameraProps = Pick<Props, "act" | "revision"> & { url: string };
function CameraView({ url, ...props }: CameraProps) {
  const [view, setView] = useState<View>();
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    api<View>(url, { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setView(data);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [url]);
  if (error) return <p role="alert">{error}</p>;
  if (!view) return <p>Loading camera view…</p>;
  return <AlignmentReview {...props} url={url} view={view} />;
}

function AlignmentReview({
  url,
  view,
  revision,
  act,
}: CameraProps & { view: View }) {
  const [record, setRecord] = useState(view.saved);
  const [anchors, setAnchors] = useState(record?.anchors ?? []);
  const [checks, setChecks] = useState(record?.checks ?? []);
  const [pending, setPending] = useState<number[]>();
  const [checking, setChecking] = useState(anchors.length >= 3);
  const [preview, setPreview] = useState(record?.alignment);
  const [confirmed, setConfirmed] = useState(!!record);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const { bird } = view;
  const [x, y] = bird.maskOrigin;
  const width = bird.width / bird.ppm,
    height = bird.height / bird.ppm;
  const bounds = extent(revision.outer);
  const pairs = [...anchors, ...checks];
  function undo() {
    setPreview(undefined);
    setConfirmed(false);
    if (pending) setPending(undefined);
    else if (checks.length) setChecks(checks.slice(0, -1));
    else {
      setAnchors(anchors.slice(0, -1));
      setChecking(false);
    }
  }
  function reset() {
    setPreview(undefined);
    setPending(undefined);
    setConfirmed(false);
    setAnchors([]);
    setChecks([]);
    setChecking(false);
  }
  function request(confirm: boolean) {
    void act(async () => {
      const init = {
        method: "POST",
        body: JSON.stringify({
          anchors,
          checks,
          previous_id: record?.id ?? view.previous_id,
          source_key: view.source_key,
          plane_key: bird.planeKey,
        }),
      };
      if (confirm) {
        const saved = await api<RecordData>(url, init);
        setRecord(saved);
        setPreview(saved.alignment);
        setConfirmed(true);
      } else setPreview(await api<Fit>(url + "/preview", init));
    });
  }
  function mark(local: number[]) {
    if (
      !ready ||
      confirmed ||
      local[0] < x ||
      local[1] < y ||
      local[0] > x + width ||
      local[1] > y + height
    )
      return;
    setPending(local);
    setPreview(undefined);
  }
  function match(target: number[]) {
    if (!pending || confirmed) return;
    const { left, top, width: w, height: h } = bounds;
    if (
      target[0] < left ||
      target[0] > left + w ||
      target[1] < top ||
      target[1] > top + h
    )
      return;
    const pair = { local: pending, target };
    if (checking) setChecks([...checks, pair]);
    else {
      setAnchors([...anchors, pair]);
      if (anchors.length >= 2) setChecking(true);
    }
    setPending(undefined);
  }
  // SVG applies the inverse rigid transform to draw the map in local metres.
  const transform = preview
    ? "rotate(" +
      (-preview.angle_rad * 180) / Math.PI +
      ") translate(" +
      preview.translation_m.map((v) => -v).join(" ") +
      ")"
    : undefined;
  return (
    <>
      {view.stale && !record && (
        <p role="alert">Calibration changed. Align this view again.</p>
      )}
      {!confirmed && (
        <p>
          Choose the same ground point in the camera and on the map. Spread
          three or more pairs across the course. Reserve another point to check
          the fit.
        </p>
      )}
      {failed && <p role="alert">Could not load the camera image.</p>}
      <div className="alignmentViews">
        <div>
          <strong>Calibrated camera</strong>
          <svg
            className="metricCanvas"
            aria-label="Calibrated camera"
            viewBox={[x, y, width, height].join(" ")}
            onClick={(e) => {
              if (
                e.currentTarget.closest("fieldset")?.disabled ||
                (checking ? checks : anchors).length >= 32
              )
                return;
              const p = metricPoint(e);
              if (p) mark(p);
            }}
          >
            <image
              href={bird.image}
              x={x}
              y={y}
              width={width}
              height={height}
              onLoad={() => setReady(true)}
              onError={() => setFailed(true)}
            />
            {preview && (
              <g className="alignmentOverlay" transform={transform}>
                <Boundary outline={revision} />
              </g>
            )}
            <Markers
              points={pairs
                .map((p) => p.local)
                .concat(pending ? [pending] : [])}
              span={Math.max(width, height)}
              count={anchors.length + (pending && !checking ? 1 : 0)}
            />
          </svg>
        </div>
        <div>
          <strong>Track map</strong>
          <svg
            className="metricCanvas"
            aria-label="Track map"
            viewBox={bounds.box}
            onClick={(e) => {
              if (e.currentTarget.closest("fieldset")?.disabled) return;
              const p = metricPoint(e);
              const matrix = e.currentTarget.getScreenCTM();
              if (!p || !matrix) return;
              // Let a click just outside a thin boundary select its surveyed vertex.
              let nearest = p;
              let distance = 6 / Math.hypot(matrix.a, matrix.b);
              for (const ring of [revision.outer, ...revision.holes]) {
                for (const vertex of ring) {
                  const gap = Math.hypot(vertex[0] - p[0], vertex[1] - p[1]);
                  if (gap < distance) {
                    nearest = vertex;
                    distance = gap;
                  }
                }
              }
              match(nearest);
            }}
          >
            <Boundary outline={revision} />
            <Markers
              points={pairs.map((p) => p.target)}
              span={bounds.span}
              count={anchors.length}
            />
          </svg>
        </div>
      </div>
      <div className="actBar">
        <span>
          <span>Fit points</span> · {anchors.length}
        </span>
        <span>
          <span>Check points</span> · {checks.length}
        </span>
        {!confirmed && (
          <strong aria-live="polite">
            {pending
              ? "Select on the map"
              : checking
                ? "Select a check point"
                : "Select a fit point"}
          </strong>
        )}
      </div>
      {preview && (
        <div className="alignmentErrors">
          <span>
            <span>Fit errors</span> · {errors(preview.fit_errors_m)}
          </span>
          <strong>
            <span>Independent errors</span> · {errors(preview.check_errors_m)}
          </strong>
          <span>
            <span>Scale difference</span> ·{" "}
            {((preview.scale_ratio - 1) * 100).toFixed(2)}%
          </span>
          <p>
            Review the overlay and errors. The map keeps its original scale.
            This alignment does not change lap times or certify accuracy.
          </p>
        </div>
      )}
      <div className="actBar">
        {confirmed ? (
          <strong role="status">
            {record?.method?.startsWith("reviewed_")
              ? "Camera match confirmed"
              : "Manual alignment saved"}
          </strong>
        ) : (
          <>
            <button disabled={!pairs.length && !pending} onClick={undo}>
              Undo pair
            </button>
            {anchors.length >= 3 && !checks.length && !pending && (
              <button
                disabled={anchors.length >= 32 && checking}
                onClick={() => setChecking(!checking)}
              >
                {checking ? "Add fit point" : "Use check point"}
              </button>
            )}
          </>
        )}
        <button onClick={reset}>Start over</button>
        {!confirmed &&
          (preview ? (
            <button className="cta" onClick={() => request(true)}>
              Confirm alignment
            </button>
          ) : (
            <button
              disabled={!checks.length || !!pending || !ready}
              className="cta"
              onClick={() => request(false)}
            >
              Preview alignment
            </button>
          ))}
      </div>
    </>
  );
}

function errors(values: number[]) {
  return values.map((v) => (v * 1000).toFixed(1)).join(" / ") + " mm";
}

function Markers({
  points,
  span,
  count,
}: {
  points: number[][];
  span: number;
  count: number;
}) {
  const radius = span * 0.027;
  return (
    <g pointerEvents="none">
      {points.map(([x, y], i) => (
        <g key={i} transform={"translate(" + x + " " + y + ")"}>
          <circle
            r={radius}
            fill={i < count ? "#174f93" : "#853714"}
            stroke="white"
            strokeWidth={radius * 0.09}
          />
          <text
            y={radius * 0.35}
            textAnchor="middle"
            fill="white"
            fontSize={radius * 1.1}
          >
            {i + 1}
          </text>
        </g>
      ))}
    </g>
  );
}
