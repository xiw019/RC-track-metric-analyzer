import { createRoot } from "react-dom/client";
import { ReplayDisplay } from "./replay/ReplayDisplay";
import { attachLanguage } from "./locale/Language";
import App from "./Studio";

attachLanguage(document);
createRoot(document.getElementById("root")!).render(
  <ReplayDisplay><App /></ReplayDisplay>,
);
