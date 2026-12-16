import { createRoot } from "react-dom/client";
import { ReplayDisplay } from "./replay/ReplayDisplay";
import App from "./Studio";

createRoot(document.getElementById("root")!).render(
  <ReplayDisplay><App /></ReplayDisplay>,
);
