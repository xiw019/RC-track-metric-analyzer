import { tr, useTranslation } from "../locale/Language";
import type { Vehicle } from "../types";

export const vehicleNameInput = { "aria-label": "Car name", placeholder: "Car name", maxLength: 60 };

function CarNumber({ number }: { number?: number | null }) {
  return useTranslation("Car") + " " + (number ?? "?");
}

// Literal names, including "Car 1", must survive a language switch verbatim.
export function vehicleLabel(value: Vehicle | string | number | undefined) {
  if (typeof value === "string") return value;
  if (typeof value === "number") return <CarNumber number={value} />;
  return value?.name || <CarNumber number={value?.number} />;
}

type PickerProps = {
  cars: Vehicle[];
  mode: "choose" | "filter";
  value: string;
  select: (id: string) => void;
};

export function VehiclePicker({ cars, mode, value, select }: PickerProps) {
  const prefix = useTranslation("Car");
  const library = useTranslation("Vehicle library");
  const prompt = mode === "filter" ? "All cars" : "Choose a vehicle";
  const create = "New identity";
  const reserved = new Set(cars.filter((car) => !car.name).map((car) => prefix + " " + car.number));
  reserved.add(tr(prompt));
  if (mode !== "filter") reserved.add(tr(create));
  return (
    <select aria-label={mode === "filter" ? "Filter by car" : "Vehicle identity"} value={value} onChange={(e) => select(e.target.value)}>
      <option value="">{prompt}</option>
      {cars.map((car) => (
        <option key={car.id} value={car.id} translate="no">
          {reserved.has(car.name) ? car.name + " · " + library : vehicleLabel(car)}
        </option>
      ))}
      {mode !== "filter" && <option value="new">{create}</option>}
    </select>
  );
}
