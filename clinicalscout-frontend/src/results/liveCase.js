// Turns the backend's replies into the shape the results screen shows.
import { factLabel } from "../facts";

const PHASES = { EARLY_PHASE1: "Early phase 1", PHASE1: "1", PHASE2: "2", PHASE3: "3", PHASE4: "4" };
const LEFT_OUT = {
  note: "A note, not a rule",
  exception: "An exception or definition, so it cannot rule you out",
  repeated: "Already listed above",
  later_stage: "For a later part of the trial",
};
const TYPES = { must_have: "Must have", must_not_have: "Must not have" };

function phaseText(phases) {
  const names = phases.map((phase) => PHASES[phase]).filter(Boolean);
  if (!names.length) return "No phase listed";
  return names[0].startsWith("Early") ? names[0] : `Phase ${names.join("/")}`;
}

// These read clearly on their own. Others need their name, such as "ECOG status: 1".
const PLAIN = ["condition", "stage", "spread", "biomarkers", "prior_treatments", "other"];

export function describeProfile(profile) {
  const who = [profile.age !== null && `Age ${profile.age}`, profile.sex?.toLowerCase()];
  const facts = profile.facts.map((fact) =>
    PLAIN.includes(fact.name) ? fact.value : `${factLabel(fact.name)}: ${fact.value}`
  );
  return `${[...who, ...facts].filter(Boolean).join(", ")}. ${profile.location}, up to ${profile.travel_miles} miles.`;
}

export function toCard({ trial, distance_miles: miles, nearest_site: site, reasons, unchecked, url }) {
  const place = [site.facility, site.city].filter(Boolean).join(", ");
  return {
    id: trial.nct_id,
    label: trial.nct_id,
    title: trial.title,
    phase: phaseText(trial.phases),
    distance: miles < 1 ? "Less than a mile away" : `${Math.round(miles)} miles away`,
    status: trial.status,
    place,
    url,
    ranking: [
      ...reasons.filter((reason) => !/miles?/.test(reason)),
      ...unchecked.map((limit) => `Has a limit on ${limit} that could not be compared`),
    ].join(". "),
  };
}

// Cloudflare's names for models start with @cf/. Two are named if the app changed provider partway.
function checkedBy(requirements) {
  const models = [...new Set(requirements.map((r) => r.model).filter(Boolean))];
  return models.map((id) => `${id.split("/").pop()} on ${id.startsWith("@cf/") ? "Cloudflare" : "Groq"}`).join(" and ");
}

export function withCheck(card, check) {
  return {
    ...card,
    check, // The backend's own reply, kept so the answers can be scored.
    status: check.status,
    fit: check.fit,
    summary: check.summary,
    checkedBy: checkedBy(check.requirements),
    questions: check.questions,
    records: check.records,
    leftOut: check.left_out.map(({ quote, reason }) => ({ quote, reason: LEFT_OUT[reason] })),
    requirements: check.requirements.map((r) => ({
      verdict: r.verdict,
      type: TYPES[r.kind],
      requirement: r.plain,
      quote: r.quote,
      explanation: r.why,
      patientFact: r.patient_facts.map((fact) => `${factLabel(fact.name)}: ${fact.value}`).join("; ") || "None found",
      settles: r.settles,
    })),
  };
}

// Says why nothing was found, and what to change.
export function explainNoMatches({ result }, miles) {
  const removed = Object.entries(result.removed_by).sort((a, b) => b[1] - a[1]);
  const reasons = {
    age: "the age limit",
    sex: "the sex the trial accepts",
    distance: "the distance to an open site",
    no_open_us_site: "no open site in the US",
    status: "not recruiting now",
    study_type: "not testing a treatment",
  };
  const parts = [`The search worked, but no recruiting trial within ${miles} miles suits these details.`];
  if (removed.length) parts.push(`Most were removed by ${reasons[removed[0][0]]} (${removed[0][1]}).`);
  if (result.found_at_any_distance) {
    parts.push(`At any distance there are ${result.found_at_any_distance}, so travelling further may help.`);
  } else {
    parts.push("A broader name for the condition may help.");
  }
  return parts.join(" ");
}
