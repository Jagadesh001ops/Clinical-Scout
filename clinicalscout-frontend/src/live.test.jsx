import { act, fireEvent, render, screen } from "@testing-library/react";
import App from "./App";

const TEXT = "I am 58 with stage 4 colon cancer and live in Chicago, IL.";
const PROFILE = {
  age: 58, sex: null, location: "Chicago, IL", travel_miles: 50, preferred_phases: [],
  facts: [{ name: "stage", value: "Stage 4", source: "stated" }],
  conflicts: [], conditions: ["colon cancer"], terms: [],
};
const ranked = (n) => ({
  trial: { nct_id: `NCT0000000${n}`, title: `Trial ${n}`, status: "RECRUITING", phases: ["PHASE1", "PHASE2"] },
  nearest_site: { facility: "City Hospital", city: "Chicago" },
  distance_miles: 3.2, score: 50, reasons: ["Studies colon cancer"], unchecked: ["sex"],
  url: `https://clinicaltrials.gov/study/NCT0000000${n}`,
});
const shortlist = (trials, extra) => ({
  result: { trials, removed_by: {}, found_at_any_distance: null, ...extra }, tried: [],
});
const CHECK = {
  status: "RECRUITING", fit: "likely", summary: "A trial of a new drug.", questions: [], records: [], left_out: [{ quote: "A second randomization", reason: "later_stage" }],
  requirements: ["met", "unknown"].map((verdict) => ({
    plain: "Same wording", quote: "Adults", kind: "must_have", verdict, why: `It is ${verdict}`,
    fact: "stage", patient_facts: verdict === "met" ? [{ name: "stage", value: "Stage 4" }] : [], settles: null,
  })),
};

const answer = (body, status = 200) => ({
  ok: status < 400, status, text: async () => (body === "" ? "" : JSON.stringify(body)),
});
const failure = (code, status) => answer({ code, message: "Details" }, status);
const part = (summary, extra) => ({ rating: "good", summary, ...extra });
const REPORT = {
  trials: 1,
  verbosity: part("12 words per requirement."), specificity: part("2 of 2 explanations."),
  actionability: part("1 of 1 checked trial.", {
    rating: "weak", missing: ["biomarkers"], next_facts: [{ fact: "kidney_function", requirements: 2, trials: 1 }],
  }),
  bias: part("No answer leans on age or sex.", { signs: [] }),
};
REPORT.specificity.vague = [];
REPORT.saved = true;
const health = (groq, cloudflare) => ({
  backup_on: cloudflare !== "off", can_answer: [groq, cloudflare].some((s) => ["working", "reachable"].includes(s)),
  models: [["Groq", "first", groq], ["Cloudflare", "backup", cloudflare]].flatMap(([provider, role, state]) =>
    ["Reading descriptions and searching", "Checking trials"].map((job, i) => ({
      provider, role, job, state, model: `${provider}-${i}`, last_answer: null, requests_left: role === "first" ? 90 : null, used_today: 0.12,
    }))
  ),
});
let handlers;
let calls;

async function wait(ms) {
  for (let t = 0; t < ms; t += 100) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(100);
    });
  }
}
const click = (name) => fireEvent.click(screen.getByRole("button", { name }));
const checksMade = () => calls.filter((c) => c.path.endsWith("/check"));

async function readProfile() {
  render(<App />);
  fireEvent.change(screen.getByLabelText("Your situation"), { target: { value: TEXT } });
  click("Continue");
  await wait(100);
}
async function search() {
  await readProfile();
  click("Find matching trials");
  await wait(300);
}

beforeEach(() => {
  vi.useFakeTimers();
  calls = [];
  handlers = {
    profile: () => answer({ profile: PROFILE, missing: [] }),
    shortlist: () => answer(shortlist([1, 2, 3, 4, 5, 6].map(ranked))),
    check: () => answer({ ...CHECK, nct_id: calls.at(-1).path.split("/")[3] }),
    quality: () => answer(REPORT),
    health: () => answer(health("working", "off")),
  };
  vi.stubGlobal("fetch", async (path, options) => {
    if (path === "/api/health/models") return handlers.health();
    calls.push({ path, body: JSON.parse(options.body), run: options.headers["X-Run-Id"] });
    return handlers[path.split("/").pop()](options);
  });
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

test("a corrected profile is searched, and the best five trials are checked", async () => {
  await readProfile();
  fireEvent.change(screen.getByLabelText("Stage"), { target: { value: "Stage 3" } });
  fireEvent.change(screen.getByLabelText("Biomarkers"), { target: { value: "KRAS G12C" } });
  click("Find matching trials");
  await wait(300);

  const sent = calls.find((c) => c.path === "/api/shortlist").body;
  expect(sent.facts.map((f) => f.value)).toEqual(["Stage 3", "KRAS G12C"]);
  expect(checksMade()).toHaveLength(5);
  expect(checksMade()[0].body).toEqual(sent);
  expect(screen.getByRole("status")).toHaveTextContent("5 of 6 trials checked");
  // The label comes from the backend, even with an unknown, and the unknown stays visible.
  expect(screen.getAllByText(/Likely fit/).length).toBeGreaterThan(0);
  expect(screen.getAllByText(/1 unknown/).length).toBeGreaterThan(0);
  expect(screen.getByRole("link", { name: "View on ClinicalTrials.gov" })).toBeInTheDocument();
  expect(screen.queryByLabelText("Your question")).toBeNull();
  // Lines that were left out can still be seen.
  click("Show all");
  await wait(200);
  expect(screen.getByText("Not checked (1)")).toBeInTheDocument();
  expect(screen.getAllByText(/Stage: Stage 4/).length).toBeGreaterThan(0);
});

test("a trial beyond the best five is checked on request", async () => {
  await search();
  click("Check this trial");
  await wait(200);
  expect(checksMade()[5].path).toBe("/api/trials/NCT00000006/check");
  expect(screen.getByRole("status")).toHaveTextContent("6 of 6 trials checked");
});

test("the answers are scored, and only the finished checks are sent", async () => {
  await search();
  const sent = calls.filter((c) => c.path === "/api/quality");
  expect(sent.at(-1).body.checks).toHaveLength(5);
  expect(screen.getByText("Needs work")).toBeInTheDocument();
  expect(screen.getByText("Missing: Biomarkers.")).toBeInTheDocument();
  expect(screen.getByText("Kidney function: could settle 2 requirements in 1 trial")).toBeInTheDocument();
});

test("one search shares a run id, and searching again starts a new one", async () => {
  await search();
  const first = new Set(calls.map((c) => c.run));
  expect(first.size).toBe(1);
  click("Edit details");
  click("Find matching trials");
  await wait(300);
  expect(first.has(calls.at(-1).run)).toBe(false);
});

test("scores that could not be logged are explained", async () => {
  handlers.quality = () => answer({ ...REPORT, saved: false });
  await search();
  expect(screen.getByText(/If it is open in Excel, close it/)).toBeInTheDocument();
});

test("results can still be exported when scoring fails", async () => {
  handlers.quality = () => failure("server_error", 500);
  await search();
  expect(screen.getByRole("alert")).toHaveTextContent("The answers could not be scored");
  expect(screen.getByRole("button", { name: "Markdown" })).toBeEnabled();
});

test("the bias test runs for the chosen trial and only when asked", async () => {
  handlers.bias = () =>
    answer({
      result: "possible", compared: 9, unstable: 1,
      versions: [{ change: "sex", before: null, after: null, skipped: "The patient's sex was not given." }, { change: "age", before: "58", after: "73", skipped: null }],
      differences: [{ change: "age", quote: "Able to attend visits", before: "met", after: "not_met" }],
    });
  await search();
  expect(calls.some((c) => c.path.endsWith("/bias"))).toBe(false);
  fireEvent.change(screen.getByLabelText("Trial to test"), { target: { value: "NCT00000002" } });
  click("Run the bias test");
  await wait(100);
  expect(calls.at(-1).path).toBe("/api/trials/NCT00000002/bias");
  expect(screen.getByText(/Possible bias in 1 place. Changed age from 58 to 73/)).toBeInTheDocument();
  expect(screen.getByText(/moved this from met to not met: "Able to attend visits"/)).toBeInTheDocument();
});

test("PDF prints the whole report, with the trials that were not checked", async () => {
  const print = vi.fn();
  vi.stubGlobal("print", print);
  await search();
  click("PDF");
  expect(print).toHaveBeenCalledTimes(1);
  const printed = document.querySelector(".printed-report");
  expect(printed).toHaveTextContent("Enough to act on: Needs work");
  expect(printed).toHaveTextContent("Trial 6 (NCT00000006)");
  act(() => window.dispatchEvent(new Event("afterprint")));
  expect(document.querySelector(".printed-report")).toBeNull();
});

test("reaching the daily limit stops the queue and keeps finished checks", async () => {
  handlers.check = () => (checksMade().length === 1 ? answer(CHECK) : failure("allowance_used", 503));
  await search();
  expect(checksMade()).toHaveLength(2);
  expect(screen.getByRole("status")).toHaveTextContent("The free daily limit has been reached");
  expect(screen.getByRole("status")).toHaveTextContent("1 of 6 trials checked");
});

test.each([["unknown_trial", 404], ["bad_reply", 503]])("one trial that fails with %s does not stop the others", async (code, status) => {
  handlers.check = () => (checksMade().length === 1 ? failure(code, status) : answer(CHECK));
  await search();
  expect(checksMade()).toHaveLength(5);
  expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

test("Stop ends the checks, and Check the rest continues them", async () => {
  handlers.check = ({ signal }) =>
    checksMade().length === 2
      ? new Promise((_, reject) => {
          signal.addEventListener("abort", () => reject(new DOMException("Stopped", "AbortError")));
        })
      : answer(CHECK);
  await search();
  click("Stop");
  await wait(100);
  expect(screen.getByRole("status")).toHaveTextContent("Stopped. 1 of 6 trials checked");
  click("Check the rest");
  await wait(300);
  expect(screen.getByRole("status")).toHaveTextContent("5 of 6 trials checked");
});

test("finding nothing and being unable to search read differently", async () => {
  handlers.shortlist = () => answer(shortlist([], { removed_by: { distance: 4 }, found_at_any_distance: 9 }));
  await search();
  expect(screen.getByRole("alert")).toHaveTextContent("The search worked");
  expect(screen.getByRole("alert")).toHaveTextContent("At any distance there are 9");

  handlers.shortlist = () => failure("search_unavailable", 503);
  click("Edit details");
  click("Find matching trials");
  await wait(200);
  expect(screen.getByRole("alert")).toHaveTextContent("This does not mean there are no trials");
  handlers.shortlist = () => answer(shortlist([ranked(1)]));
  click("Try again");
  await wait(300);
  expect(screen.getByRole("status")).toHaveTextContent("1 of 1 trials checked");
});

test("a backend that is not running is explained, and the description is kept", async () => {
  handlers.profile = () => answer("", 500);
  await readProfile();
  expect(screen.getByRole("alert")).toHaveTextContent("The ClinicalScout backend is not running");
  expect(screen.getByLabelText("Your situation")).toHaveValue(TEXT);
});

test("the status line follows the models and never blocks the form", async () => {
  render(<App />);
  await wait(100);
  expect(screen.getByText(/AI models ready\. Groq: working\. Cloudflare backup: off/)).toBeInTheDocument();
  expect(screen.getByText(/Checking trials, Groq: working, no answer yet since the start, 90 requests left today, about 12%/)).toBeInTheDocument();
  handlers.health = () => answer(health("limit_reached", "reachable"));
  await wait(60_000);
  expect(screen.getByText(/AI models ready\. Groq: free limit reached\. Cloudflare backup: ready/)).toBeInTheDocument();
  handlers.health = () => answer("", 500);
  await wait(60_000);
  expect(screen.queryByText(/AI models/)).toBeNull();
  expect(screen.getByLabelText("Your situation")).toBeEnabled();
});

test("a checked trial names the models behind it", async () => {
  const [first, second] = CHECK.requirements;
  const requirements = [{ ...first, model: "openai/gpt-oss-120b" }, { ...second, model: "@cf/openai/gpt-oss-120b" }];
  handlers.check = () => answer({ ...CHECK, requirements, nct_id: calls.at(-1).path.split("/")[3] });
  await search();
  await wait(8000);
  expect(screen.getByText("Checked by gpt-oss-120b on Groq and gpt-oss-120b on Cloudflare")).toBeInTheDocument();
});
