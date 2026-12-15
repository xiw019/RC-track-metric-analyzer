import {
  ArrowLeftRight,
  CircuitBoard,
  Cpu,
  Fingerprint,
  LoaderCircle,
  ScanSearch,
  Zap,
} from "lucide-react";
import type { EngineOptions } from "./engine";
import "./engine-panel.css";

export type DeviceInfo = {
  gpu_name: string | null;
  memory_mib: number | null;
  cuda_available: boolean;
  rf_detr: boolean;
  recommended: "cpu" | "cuda";
  reason: string;
  accelerator?: "cuda" | "coreml" | null;
};

type Props = {
  info: DeviceInfo | null;
  options: EngineOptions;
  multiple: boolean;
  shortClip: boolean;
  onChange: (next: EngineOptions) => void;
  disabled?: boolean;
  error?: string;
};

const devices = [
  ["auto", "Auto"],
  ["cuda", "GPU"],
  ["cpu", "CPU"],
] as const;

export default function EnginePanel({
  info,
  options,
  multiple,
  shortClip,
  onChange,
  disabled,
  error,
}: Props) {
  const pending = !info && !error;
  const ready = !!info?.rf_detr;
  const enabled = ready && options.rf_detr;
  const gpu = ready && info.cuda_available;
  const autoGPU = gpu && info.recommended === "cuda";
  const device = options.device === "cuda" && !gpu ? "auto" : options.device;
  const label = pending
    ? "Checking graphics hardware…"
    : info?.gpu_name || "CPU tracking";
  const status =
    error ||
    (pending
      ? "Checking whether RF-DETR can use the GPU."
      : ready && !enabled
        ? "Enable RF-DETR to select its processing device."
        : info?.reason);
  const processor =
    device === "auto"
      ? autoGPU
        ? "Auto GPU"
        : "Auto CPU"
      : device.toUpperCase();
  return (
    <details className="engine-options">
      <summary>
        Tracking settings
        <small>
          {pending
            ? "Checking…"
            : error
              ? "Check device"
              : (enabled ? processor : "Detector off") +
                (options.bidirectional ? " · Bidirectional" : "")}
        </small>
      </summary>
      <section className="engine-panel" aria-label="Tracking engine">
        <label className="toggle">
          <ScanSearch size={16} />
          RF-DETR gap detection
          <input
            type="checkbox"
            checked={enabled}
            disabled={disabled || !ready}
            onChange={(e) =>
              onChange({ ...options, rf_detr: e.target.checked })
            }
          />
        </label>
        <div className="ep-hardware" aria-live="polite">
          <div className="ep-card">
            {pending ? (
              <LoaderCircle className="spin" size={15} />
            ) : info?.gpu_name ? (
              <CircuitBoard size={16} />
            ) : (
              <Cpu size={15} />
            )}
            <span title={label}>{label}</span>
            {!!info?.memory_mib && (
              <small title={info.memory_mib + " MiB of video memory"}>
                {(info.memory_mib / 1024).toFixed(1)} GiB
              </small>
            )}
          </div>
          <p className={error ? "ep-warning" : undefined}>
            {enabled && autoGPU && <Zap size={12} aria-hidden="true" />}
            {status}
          </p>
        </div>
        <div
          className="segments ep-devices"
          role="group"
          aria-label="RF-DETR device"
        >
          {devices.map(([id, name]) => (
            <button
              key={id}
              type="button"
              disabled={disabled || !enabled || (id === "cuda" && !gpu)}
              aria-pressed={id === device}
              onClick={() => onChange({ ...options, device: id })}
              title={id === "cuda" && !gpu ? status : undefined}
            >
              {name}
              {id === "auto" && enabled && (
                <span>{autoGPU ? "GPU" : "CPU"}</span>
              )}
            </button>
          ))}
        </div>
        <label
          className="toggle ep-refine"
          title="Check gaps by tracking from both ends of the missing segment."
        >
          <ArrowLeftRight size={16} />
          Bidirectional tracking
          <input
            type="checkbox"
            checked={options.bidirectional}
            disabled={disabled}
            onChange={(e) =>
              onChange({ ...options, bidirectional: e.target.checked })
            }
          />
        </label>
        {multiple && (
          <div className="ep-appearance">
            <label className="toggle">
              <Fingerprint size={16} />
              Learn car appearance
              <input
                type="checkbox"
                aria-describedby="appearance-help"
                checked={options.learn_appearance && !shortClip}
                disabled={disabled || shortClip}
                onChange={(e) =>
                  onChange({ ...options, learn_appearance: e.target.checked })
                }
              />
            </label>
            <p id="appearance-help">
              {shortClip
                ? "Select more than 5 seconds to learn car appearance."
                : options.learn_appearance
                  ? "Uses the CPU to learn from clear views in this clip. The model stays in memory during tracking."
                  : "Uses standard tracking without training on this clip."}
            </p>
          </div>
        )}
      </section>
    </details>
  );
}
