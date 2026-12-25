import { useEffect, useState } from "react";
import { Camera, RefreshCw, Smartphone, X } from "lucide-react";
import PhotoArchive from "./PhotoArchive";
import { policies } from "./cameraState";
import { cameraRead } from "./cameraRead";

type Device = { id: string; name: string };
type Inputs = { windows: boolean; devices: Device[] };

type Props = {
  start: (
    device?: string,
    automatic?: string,
    scope?: string,
    name?: string,
  ) => void;
  close: () => void;
  busy: boolean;
};

export default function CameraPicker({ start, close, busy }: Props) {
  const [scope, setScope] = useState("all");
  const [name, setName] = useState("");
  const warningKey = "rcTrack.live.warning.v1";
  const [hide, setHide] = useState(false);
  const [confirmed, confirm] = useState(() => {
    try {
      return localStorage.getItem(warningKey) === "yes";
    } catch {
      return false;
    }
  });
  const [choice, setPolicy] = useState<string>();
  const [inputs, setInputs] = useState<Inputs>();
  // Timing data and racing lines are always saved. Video only on request.
  const policy = choice ?? "data";
  const [selected, setSelected] = useState("");
  const [attempt, refresh] = useState(0);
  const [error, setError] = useState("");

  const blocked = busy || (!!policy && !confirmed);
  function launch(id?: string) {
    start(
      id,
      policy || undefined,
      policy ? scope : undefined,
      policy ? name.trim() : undefined,
    );
  }
  useEffect(() => {
    setInputs(undefined);
    setError("");
    return cameraRead<Inputs>(
      "/live/devices",
      (next) => {
        setError("");
        setInputs(next);
        setSelected((id) =>
          next.devices.some((item) => item.id === id)
            ? id
            : next.devices.length === 1
              ? next.devices[0].id
              : "",
        );
      },
      () => setError("Could not list cameras. Retrying…"),
    );
  }, [attempt]);

  return (
    <>
      <div className="liveBar">
        <Camera size={18} />
        <strong>Live camera</strong>
        <div className="push" />
        <button disabled={busy} onClick={close}>
          <X size={15} /> Close
        </button>
      </div>
      <div className="liveBar">
        <label htmlFor="timingMode">Timing mode</label>
        <select
          id="timingMode"
          disabled={busy}
          value={policy && "automatic"}
          onChange={(e) => setPolicy(e.target.value && "data")}
        >
          <option value="automatic">Automatic timing</option>
          <option value="">Manual recording</option>
        </select>
        {policy && (
          <>
            <label htmlFor="keepVideo">Keep video</label>
            <select
              id="keepVideo"
              disabled={busy}
              value={policy}
              onChange={(e) => setPolicy(e.target.value)}
            >
              {Object.entries(policies).map(([key, label]) => (
                <option key={key} value={key}>
                  {label}
                </option>
              ))}
            </select>
            <label htmlFor="timingScope">Vehicles to time</label>
            <select
              id="timingScope"
              value={scope}
              disabled={busy}
              onChange={(e) => setScope(e.target.value)}
            >
              <option value="all">All cars</option>
              <option value="selected">Selected cars only</option>
            </select>
            <label htmlFor="runName">Run name</label>
            <input
              id="runName"
              disabled={busy}
              placeholder="Optional"
              maxLength={120}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </>
        )}
      </div>
      {policy && policy !== "data" && <PhotoArchive disabled={busy} />}
      {policy && !confirmed && (
        <section className="liveNotice">
          <strong>Experimental live timing</strong>
          <p>
            Use a powerful computer. Live detection runs on the CPU. A dedicated
            GPU with CUDA is recommended for supported video analysis.
          </p>
          <p>
            Slow processing can miss laps or confuse cars. Check the results
            before using them for competition.
          </p>
          <label>
            <input
              type="checkbox"
              checked={hide}
              onChange={(e) => setHide(e.target.checked)}
            />{" "}
            Do not show again
          </label>
          <button
            onClick={() => {
              confirm(true);
              if (hide)
                try {
                  localStorage.setItem(warningKey, "yes");
                } catch {
                  /* Private window */
                }
            }}
          >
            I understand, continue
          </button>
        </section>
      )}
      <div className="cameraSources">
        {inputs?.windows !== false && (
          <div>
            <h3>Windows camera</h3>
            <div className="cameraDevices">
              <select
                aria-label="Windows camera"
                value={selected}
                disabled={busy || !inputs?.devices.length}
                onChange={(e) => setSelected(e.target.value)}
              >
                {!selected && (
                  <option value="">
                    {!inputs && !error
                      ? "Looking for cameras…"
                      : inputs?.devices.length
                        ? "Choose a camera"
                        : "No camera found"}
                  </option>
                )}
                {inputs?.devices.map(({ id, name }, index) => (
                  <option key={id} value={id} translate="no">
                    {index + 1} · {name}
                  </option>
                ))}
              </select>
              <button
                disabled={busy || (!inputs && !error)}
                onClick={() => refresh((n) => n + 1)}
              >
                <RefreshCw size={15} /> Refresh
              </button>
            </div>
            {error && (
              <p role="alert" className="liveWarn">
                {error}
              </p>
            )}
            <p>
              Preview the live picture first. Recording and timing stay off
              until you start them.
            </p>
            <button
              className="cta"
              disabled={blocked || !selected || !inputs}
              onClick={() => launch(selected)}
            >
              <Camera size={16} /> Open camera
            </button>
          </div>
        )}
        <div>
          <h3>Phone camera</h3>
          <p>
            Use a trusted local network. Connecting opens a temporary RTMP
            receiver for your phone.
          </p>
          <button disabled={blocked} onClick={() => launch()}>
            <Smartphone size={16} /> Connect a phone
          </button>
        </div>
      </div>
    </>
  );
}
