import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./index.css";

// Apply the saved theme before first paint (avoids a dark→light flash on the login page).
try {
  if (localStorage.getItem("synthora.theme") === "light") document.documentElement.classList.add("light");
} catch {
  /* ignore */
}

const root = document.getElementById("root");
if (!root) throw new Error("#root element missing from index.html");

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
