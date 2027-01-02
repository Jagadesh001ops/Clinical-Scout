// Every call to the backend. A failure throws an ApiError with a code the screens can explain.
export class ApiError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

// Every step of one search carries the same id, so its rows in the metrics files can be joined.
let run = { id: crypto.randomUUID(), searched: false };
const newRun = () => {
  run = { id: crypto.randomUUID(), searched: false };
};

const post = (path, body, signal) =>
  send(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Run-Id": run.id },
    body: JSON.stringify(body),
    signal,
  });

async function send(path, options) {
  let response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError("backend_unreachable", "The ClinicalScout backend is not running.");
  }
  const text = await response.text();
  // Without a backend, the development server answers with an empty error page.
  if (!text) throw new ApiError("backend_unreachable", "The ClinicalScout backend is not running.");
  let data = null;
  try {
    data = JSON.parse(text);
  } catch {
    // Not JSON, so it is handled as an unexpected answer below.
  }
  if (response.ok && data) return data;
  if (data?.code) throw new ApiError(data.code, data.message);
  if (response.status === 422) {
    throw new ApiError("invalid", "Some details could not be used. Please check them and try again.");
  }
  throw new ApiError("server_error", "Something went wrong in the backend. Its window shows the details.");
}

export function readProfile(text, signal) {
  newRun();
  return post("/profile", { text }, signal);
}
export function findTrials(profile, signal) {
  // Searching again, for example with edited details, is a run of its own.
  if (run.searched) newRun();
  run.searched = true;
  return post("/shortlist", profile, signal);
}
export const checkTrial = (nctId, profile, signal) => post(`/trials/${nctId}/check`, profile, signal);
export const scoreAnswers = (profile, checks, signal) => post("/quality", { profile, checks }, signal);
export const testBias = (profile, check, signal) => post(`/trials/${check.nct_id}/bias`, { profile, check }, signal);

export const modelHealth = (signal) => send("/health/models", { signal });

const EXPLANATIONS = {
  backend_unreachable: "The ClinicalScout backend is not running. Start it, then try again.",
  allowance_used: "The free daily limit has been reached. Please try again later.",
  model_unavailable: "The AI model is not available right now.",
  bad_reply: "The AI model gave an answer that could not be used. Please try again.",
  search_unavailable: "ClinicalTrials.gov cannot be searched right now. This does not mean there are no trials.",
};

export function explain(error) {
  const text = EXPLANATIONS[error.code] ?? error.message;
  // The backend's own words help here, for example when the Groq key is missing.
  return error.code === "model_unavailable" ? `${text} ${error.message}.` : text;
}
