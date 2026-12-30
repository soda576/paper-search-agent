import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import App from "./App";
import "./app.css";
import "./workbench.css";
import "./desktop-workspace.css";
import "./research/study.css";

if (new URLSearchParams(location.search).get("window") === "mac") {
  document.documentElement.dataset.window = "mac";
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
