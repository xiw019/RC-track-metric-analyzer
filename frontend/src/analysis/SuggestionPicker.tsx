import { Check, X } from "lucide-react";
import type { Car, Video } from "../types";
import { carColor } from "../replay/paths";
import { cropForCar, type Suggestion } from "./selection";
import "./suggestion-picker.css";

export default function SuggestionPicker({
  video,
  frame,
  suggestions,
  selected,
  pick,
  clear,
  fallback,
}: {
  video: Video;
  frame: number;
  suggestions: Suggestion[];
  selected: (Car | undefined)[];
  pick: (match: Suggestion) => void;
  clear: () => void;
  fallback?: boolean;
}) {
  const image = "/api/videos/" + video.id + "/frames/" + frame;
  return (
    <div className="rf-picker">
      <div className="line">
        <span>Click each car to add it.{fallback && " Using CPU."}</span>
        <button
          className="text-btn"
          aria-label="Clear suggestions"
          onClick={clear}
        >
          <X size={14} />
        </button>
      </div>
      <div className="rf-options" role="group" aria-label="Detected cars">
        {suggestions.map((s, i) => {
          const car = selected[i];
          const action = car ? "Focus " + car.name : "Add detection " + (i + 1);
          const score = Math.round(s.score * 100) + "%";
          return (
            <button
              key={i}
              type="button"
              onClick={() => pick(s)}
              title={action + " · " + score + " confidence"}
              aria-label={action}
              style={car ? { borderColor: carColor(car.id) } : undefined}
            >
              <svg
                viewBox={cropForCar(s.bbox, video.width, video.height)}
                aria-hidden="true"
              >
                <image href={image} width={video.width} height={video.height} />
              </svg>
              <span>
                {car ? (
                  <>
                    <Check size={13} color={carColor(car.id)} />
                    <b>{car.name}</b>
                  </>
                ) : (
                  <>
                    RF {i + 1}
                    <small>{score}</small>
                  </>
                )}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
