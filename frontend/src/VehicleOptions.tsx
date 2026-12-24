import { useTranslation } from "./locale/Language";
import type { Vehicle } from "./types";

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

export function VehicleOptions({ cars }: { cars: Vehicle[] }) {
  const prefix = useTranslation("Car");
  const library = useTranslation("Vehicle library");
  const numbers = new Set(cars.filter((car) => !car.name).map((car) => prefix + " " + car.number));
  return cars.map((car) => (
    <option key={car.id} value={car.id} translate="no">
      {numbers.has(car.name) ? car.name + " · " + library : vehicleLabel(car)}
    </option>
  ));
}
