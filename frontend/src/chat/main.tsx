import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource/figtree/400.css";
import "@fontsource/figtree/500.css";
import "@fontsource/figtree/700.css";
import "./chat.css";
import ChatApp from "./ChatApp";

createRoot(document.getElementById("root")!).render(<StrictMode><ChatApp /></StrictMode>);
