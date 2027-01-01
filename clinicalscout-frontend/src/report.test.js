import { buildReport, toMarkdown } from "./results/report";

const trial = {
  id: "NCT00000001", title: "A *new* drug", phase: "Phase 2", distance: "3 miles away", status: "RECRUITING",
  url: "https://clinicaltrials.gov/study/NCT00000001", fit: "possible", summary: "Tests a drug.", check: {},
  questions: ["Is it safe?"], records: [], leftOut: [{ quote: "Note: x", reason: "A note, not a rule" }],
  requirements: [
    { verdict: "unknown", type: "Must have", requirement: "Your kidneys work", quote: '=2+3, "eGFR" <script>', explanation: "Not mentioned.", patientFact: "None found", settles: "A test" },
  ],
};
const open = { id: "NCT00000002", title: "Other", distance: "9 miles away", url: "https://clinicaltrials.gov/study/NCT00000002" };
const results = { patient: "Age 58.", note: "Not advice.", trials: [trial, open], report: null, tests: {}, when: new Date(2026, 0, 2) };

test("Markdown shows trial text as text, and keeps links usable", () => {
  const text = toMarkdown(buildReport(results));
  expect(text).toContain("## A \\*new\\* drug (NCT00000001)");
  expect(text).toContain('> =2+3, "eGFR" \\<script\\>');
  expect(text).toContain("https://clinicaltrials.gov/study/NCT00000001\n");
  expect(text).toContain("These answers have not been scored.");
  expect(text).toContain("## Trials that were not checked\n\n- Other (NCT00000002)");
});
