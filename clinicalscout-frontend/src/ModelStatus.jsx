import { useEffect, useState } from "react";
import { modelHealth } from "./api";

const REFRESH_MS = 60_000;
const STATES = {
  working: "working",
  reachable: "ready",
  limit_reached: "free limit reached",
  unreachable: "cannot be reached",
  key_rejected: "key not accepted",
  key_missing: "key missing",
  not_listed: "model not offered",
  off: "off",
};
const WORST_FIRST = ["key_missing", "key_rejected", "unreachable", "not_listed", "limit_reached", "off", "reachable", "working"];

const worst = (models) => WORST_FIRST.find((state) => models.some((m) => m.state === state));
const time = (date) => new Date(date).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

function describe(model) {
  const parts = [STATES[model.state]];
  if (model.state !== "off") {
    parts.push(model.last_answer ? `last answered at ${time(model.last_answer)}` : "no answer yet since the start");
    if (model.requests_left !== null) parts.push(`${model.requests_left} requests left today`);
    parts.push(`about ${Math.round(model.used_today * 100)}% of the free daily limit used here`);
  }
  return parts.join(", ");
}

// One line that says whether the AI models can be used. Asking costs no tokens.
function ModelStatus() {
  const [health, setHealth] = useState(null);

  useEffect(() => {
    const request = new AbortController();
    const read = () =>
      modelHealth(request.signal)
        .then(setHealth)
        .catch((error) => error.name !== "AbortError" && setHealth(null));
    read();
    const timer = setInterval(read, REFRESH_MS);
    return () => {
      clearInterval(timer);
      request.abort();
    };
  }, []);

  if (!health) return null; // The form itself says so when the backend is not running.
  const providers = Map.groupBy(health.models, (m) => m.provider);
  const line = [...providers].map(
    ([name, models]) => `${name}${models[0].role === "backup" ? " backup" : ""}: ${STATES[worst(models)]}`
  );
  return (
    <details className="model-status">
      <summary>
        {health.can_answer ? "AI models ready. " : "Some AI models cannot be used right now. "}
        {line.join(". ")}
      </summary>
      <ul>
        {health.models.map((model) => (
          <li key={model.model}>
            {model.job}, {model.provider}: {describe(model)}
          </li>
        ))}
      </ul>
      <p>The share of the daily limit is an estimate. It leaves out other uses of the same key.</p>
    </details>
  );
}

export default ModelStatus;
