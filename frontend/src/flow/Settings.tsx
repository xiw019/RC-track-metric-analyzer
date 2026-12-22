import { useEffect, type ReactNode } from "react";
import { Car, FlaskConical, Map as TrackMap } from "lucide-react";
import type { DeviceInfo } from "../analysis/EnginePanel";
import type { EngineOptions } from "../analysis/engine";
import { FlowHead } from "./Flow";
import { setPreferences, useStoredPreferences } from "./preferences";

export type TrackSettings = {
  grid: string;
  finish: string;
  limits: string;
  lens: string;
  onGrid?: () => void;
  onFinish?: () => void;
  onLimits?: () => void;
  onLens?: () => void;
};

function Switch({
  on,
  label,
  disabled,
  set,
}: {
  on: boolean;
  label: string;
  disabled?: boolean;
  set: (on: boolean) => void;
}) {
  return (
    <button
      type="button"
      role="switch"
      className="switch"
      aria-checked={on}
      aria-label={label}
      disabled={disabled}
      onClick={() => set(!on)}
    />
  );
}

function Row({ title, sub, off, children }: { title: string; sub: string; off?: boolean; children: ReactNode }) {
  return (
    <div className="setting" data-off={off || undefined}>
      <div>
        <b>{title}</b>
        <small>{sub}</small>
      </div>
      {children}
    </div>
  );
}

export type StudioSettings = {
  close: () => void;
  info: DeviceInfo | null;
  error: string;
  options: EngineOptions;
  onOptions: (next: EngineOptions) => void;
};

export default function Settings({
  close,
  track,
  info,
  error,
  options,
  onOptions,
  locked,
}: StudioSettings & { track?: TrackSettings; locked: boolean }) {
  const prefs = useStoredPreferences();
  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === "Escape" && close();
    document.addEventListener("keydown", esc);
    return () => document.removeEventListener("keydown", esc);
  }, [close]);
  const ready = !!info?.rf_detr;
  const gpu = !!info?.cuda_available;
  const chip = info?.accelerator === "coreml" ? "Mac's GPU" : "graphics card";
  const go = (fn?: () => void) =>
    fn &&
    (() => {
      close();
      fn();
    });
  return (
    <div className="settings-screen" role="dialog" aria-modal="true" aria-label="Settings">
      <div className="shell">
        <FlowHead
          title="Settings"
          sub="Everything here is already set up to work well. Change it only if something looks wrong."
        >
          <button type="button" className="cta" onClick={close} autoFocus>
            Done
          </button>
        </FlowHead>
        <div className="settings-cols">
          <section className="pane settings-group" aria-label="Track">
            <header>
              <TrackMap size={20} />
              <div>
                <h2>Track</h2>
                <p>{track ? "For this video. Affects speed, distance and laps." : "Open a video to change its track."}</p>
              </div>
            </header>
            <Row title="Floor grid" sub={track?.grid ?? "Not set"} off={!track}>
              <button type="button" disabled={!track?.onGrid || locked} onClick={go(track?.onGrid)}>Adjust</button>
            </Row>
            <Row title="Finish line" sub={track?.finish ?? "Not set"} off={!track}>
              <button type="button" disabled={!track?.onFinish || locked} onClick={go(track?.onFinish)}>Move</button>
            </Row>
            <Row title="Track limits" sub={track?.limits ?? "Ignore anything off the track"} off={!track}>
              <button type="button" disabled={!track?.onLimits || locked} onClick={go(track?.onLimits)}>Draw</button>
            </Row>
            <Row title="Wide-angle lens" sub={track?.lens ?? "Straighten curved edges"} off={!track}>
              <button type="button" disabled={!track?.onLens || locked} onClick={go(track?.onLens)}>Correct</button>
            </Row>
          </section>
          <section className="pane settings-group" aria-label="Car tracking">
            <header>
              <Car size={20} />
              <div>
                <h2>Car tracking</h2>
                <p>How Studio follows your cars.</p>
              </div>
            </header>
            <Row
              title="Processing"
              sub={
                error ||
                (!info
                  ? "Checking this computer…"
                  : gpu
                    ? `Uses your ${chip} when it is faster`
                    : "Uses the processor. No supported graphics chip was found.")
              }
            >
              <select
                aria-label="Processing"
                value={options.device === "cuda" && !gpu ? "auto" : options.device}
                disabled={locked || !ready || !options.rf_detr}
                onChange={(e) => onOptions({ ...options, device: e.target.value as EngineOptions["device"] })}
              >
                <option value="auto">Automatic</option>
                <option value="cuda" disabled={!gpu}>Graphics chip</option>
                <option value="cpu">Processor only</option>
              </select>
            </Row>
            <Row
              title="Find cars again after a gap"
              sub={ready ? "When a car goes behind a barrier or bridge" : "The car finder is not installed in this copy"}
              off={!ready}
            >
              <Switch
                label="Find cars again after a gap"
                on={ready && options.rf_detr}
                disabled={locked || !ready}
                set={(on) => onOptions({ ...options, rf_detr: on })}
              />
            </Row>
            <Row title="Double-check gaps" sub="Follow each gap forward and backward. Takes longer.">
              <Switch
                label="Double-check gaps"
                on={options.bidirectional}
                disabled={locked}
                set={(on) => onOptions({ ...options, bidirectional: on })}
              />
            </Row>
            <Row title="Tell similar cars apart" sub="Learns how your cars look in this clip. Takes longer.">
              <Switch
                label="Tell similar cars apart"
                on={options.learn_appearance}
                disabled={locked}
                set={(on) => onOptions({ ...options, learn_appearance: on })}
              />
            </Row>
          </section>
          <section className="pane settings-group" aria-label="Experimental">
            <header>
              <FlaskConical size={20} />
              <div>
                <h2>Experimental</h2>
                <p>New ideas that may not work on every track.</p>
              </div>
              <Switch label="Experimental features" on={prefs.experimental} set={(on) => setPreferences({ experimental: on })} />
            </header>
            <Row title="Interlocking foam mats" sub="Search only for dotted tile joints" off={!prefs.experimental}>
              <Switch
                label="Interlocking foam mats"
                on={prefs.experimental && prefs.dotted}
                disabled={!prefs.experimental}
                set={(on) => setPreferences({ dotted: on })}
              />
            </Row>
            <Row title="Show technical details" sub="Match scores, frame numbers and grid error">
              <Switch
                label="Show technical details"
                on={prefs.technical}
                set={(on) => setPreferences({ technical: on })}
              />
            </Row>
          </section>
        </div>
      </div>
    </div>
  );
}
