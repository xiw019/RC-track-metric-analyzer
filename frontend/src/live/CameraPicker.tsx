import { useEffect, useState } from "react";
import { Camera, RefreshCw, Smartphone, X } from "lucide-react";
import { api } from "../api";

type Device = { id: string; name: string };
type Inputs = { windows: boolean; devices: Device[] };

type Props = {
  start: (device?: string, automatic?: string) => void;
  close: () => void;
  busy: boolean;
};

export default function CameraPicker({ start, close, busy }: Props) {
  const [policy, setPolicy] = useState("");
  const [inputs, setInputs] = useState<Inputs>();
  const [selected, setSelected] = useState("");
  const [attempt, refresh] = useState(0);
  const [error, setError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setInputs(undefined);
    setError("");
    api<Inputs>("/live/devices", { signal })
      .then((next) => {
        if (signal.aborted) return;
        setInputs(next);
        setSelected((id) =>
          next.devices.some((item) => item.id === id)
            ? id
            : next.devices.length === 1
              ? next.devices[0].id
              : "",
        );
      })
      .catch((e: Error) => {
        if (!signal.aborted) setError(e.message);
      });
    return () => controller.abort();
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
          value={policy}
          onChange={(e) => setPolicy(e.target.value)}
        >
          <option value="">Manual recording</option>
          <option value="data">Automatic · data only</option>
          <option value="activity">Automatic · driving clips</option>
          <option value="continuous">Automatic · all video</option>
        </select>
        {policy && (
          <small>
            Confirm the area and finish line once. Cars join and leave
            automatically.
          </small>
        )}
      </div>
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
            {policy ? (
              <p>
                Practice timing is experimental. Check car identities after
                close passes.
              </p>
            ) : (
              <p>
                Record video without audio. Stop and save after at least two
                seconds to create a run.
              </p>
            )}
            <button
              className="cta"
              disabled={busy || !selected || !inputs}
              onClick={() => start(selected, policy || undefined)}
            >
              <Camera size={16} /> {policy ? "Open camera" : "Start recording"}
            </button>
          </div>
        )}
        <div>
          <h3>Phone camera</h3>
          <p>
            Use a trusted local network. Connecting opens a temporary RTMP
            receiver for your phone.
          </p>
          <button
            disabled={busy}
            onClick={() => start(undefined, policy || undefined)}
          >
            <Smartphone size={16} /> Connect a phone
          </button>
        </div>
      </div>
    </>
  );
}
