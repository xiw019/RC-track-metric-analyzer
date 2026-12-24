import { tr } from "./locale/Language";
import type { Vehicle } from "./types";

export function vehicleLabel(car?: Vehicle) {
  return car?.name || tr("Car") + " " + (car?.number ?? "?");
}

export function VehicleOptions({ cars }: { cars: Vehicle[] }) {
  return cars.map((car) => (
    <option key={car.id} value={car.id} translate="no">{vehicleLabel(car)}</option>
  ));
}
