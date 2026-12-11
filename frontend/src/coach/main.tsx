import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/500.css";
import "@fontsource/ibm-plex-sans/600.css";
import "../console/console.css";
import "./coach.css";
import CoachApp from "./CoachApp";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <CoachApp />
  </StrictMode>,
);
