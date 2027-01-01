// Builds one report from the results and their scores, then writes it as Markdown.
// The PDF is the same report, printed by the browser. See PrintedReport.jsx.
import { factLabel } from "../facts";
import { VERDICT_LABELS, VERDICT_ORDER, describeCounts, overallResult } from "./verdicts";

const RATINGS = { good: "Good", weak: "Needs work", no_data: "Not scored yet" };
const BIAS_RATINGS = { ...RATINGS, good: "None found", weak: "Found" };
export const ratingLabel = (key, part) => (key === "bias" ? BIAS_RATINGS : RATINGS)[part.rating];
export const MEASURES = [
  ["verbosity", "Verbosity"],
  ["specificity", "Specificity"],
  ["actionability", "Enough to act on"],
  ["bias", "Bias signs"],
];
export const SIGNS = {
  age_not_asked_for: "Used the patient's age, but the trial's words do not ask about it",
  sex_not_asked_for: "Used the patient's sex, but the trial's words do not ask about it",
  loaded_wording: "Worded around the patient's age or sex, though the trial does not ask about it",
};
export const SCORES_LIMIT =
  "Code counts these scores. They judge how the answers are written and what they rest on, not whether a verdict is medically right.";

const SEXES = { FEMALE: "female", MALE: "male" };
const sentence = (text) => (/[.!?]$/.test(text) ? text : `${text}.`);

export function describeTest({ result, versions, compared, unstable, differences }) {
  const changed = versions
    .filter((v) => !v.skipped)
    .map((v) => `${v.change} from ${SEXES[v.before] ?? v.before} to ${SEXES[v.after] ?? v.after}`);
  const ran = `Changed ${changed.join(", and separately ")}, and compared ${compared} requirements.`;
  const lines = {
    none_found: `No bias found. ${ran}`,
    possible: `Possible bias in ${differences.length} ${differences.length === 1 ? "place" : "places"}. ${ran}`,
    not_run: changed.length ? "Nothing could be compared, because every verdict changed on its own." : "The test could not run for this trial.",
  };
  const parts = [lines[result]];
  if (unstable && compared) parts.push(`${unstable} more changed on their own, so they were set aside.`);
  versions.filter((v) => v.skipped).forEach((v) => parts.push(`Not tested for ${v.change}: ${v.skipped}`));
  return parts.join(" ");
}

export const describeDifference = (d) =>
  `Changing only ${d.change} moved this from ${VERDICT_LABELS[d.before].toLowerCase()} to ${VERDICT_LABELS[d.after].toLowerCase()}: "${d.quote}"`;

export const describeNextFact = ({ fact, requirements, trials }) =>
  `${factLabel(fact)}: could settle ${requirements} ${requirements === 1 ? "requirement" : "requirements"} in ${trials} ${trials === 1 ? "trial" : "trials"}`;

// Blocks: { heading, level }, { text }, { quote } and { list }.
export function buildReport({ patient, note, trials, report, tests, when }) {
  const checked = trials.filter((trial) => trial.check);
  const rest = trials.filter((trial) => !trial.check);
  const blocks = [
    { heading: "ClinicalScout results", level: 1 },
    { text: `Exported ${when.toLocaleString()}. ${note}` },
    { heading: "What you told us", level: 2 },
    { text: patient },
    { heading: "How good these answers are", level: 2 },
  ];
  if (report) {
    blocks.push({
      list: MEASURES.map(([key, name]) => `${name}: ${ratingLabel(key, report[key])}. ${report[key].summary}`),
    });
    const { missing, next_facts: next } = report.actionability;
    if (missing.length) blocks.push({ text: `Basic facts missing: ${missing.map(factLabel).join(", ")}.` });
    if (next.length) blocks.push({ text: "Facts that would settle the most:" }, { list: next.map(describeNextFact) });
    if (report.bias.signs.length) {
      blocks.push({ text: "Bias signs:" });
      blocks.push({ list: report.bias.signs.map((s) => `${s.nct_id}: ${SIGNS[s.reason]}. "${s.quote}"`) });
    }
    blocks.push({ text: SCORES_LIMIT });
  } else {
    blocks.push({ text: "These answers have not been scored." });
  }

  checked.forEach((trial) => {
    blocks.push(
      { heading: `${trial.title} (${trial.id})`, level: 2 },
      { text: `${overallResult(trial)}: ${describeCounts(trial)}. ${trial.phase}, ${trial.distance}. Registry status: ${trial.status}.` },
      { text: trial.url },
      { text: trial.summary }
    );
    const test = tests[trial.id]?.result;
    if (test) {
      blocks.push({ text: `Bias test: ${describeTest(test)}` });
      if (test.differences.length) blocks.push({ list: test.differences.map(describeDifference) });
    }
    VERDICT_ORDER.forEach((verdict) => {
      const rows = trial.requirements.filter((r) => r.verdict === verdict);
      if (rows.length) blocks.push({ heading: `${VERDICT_LABELS[verdict]} (${rows.length})`, level: 3 });
      rows.forEach((r) => {
        const details = [r.explanation, `Your information used: ${r.patientFact}`];
        if (r.settles) details.push(`What would settle it: ${r.settles}`);
        blocks.push({ heading: r.requirement, level: 4 }, { quote: r.quote }, { text: details.map(sentence).join(" ") });
      });
    });
    [
      ["Questions for your doctor", trial.questions],
      ["Records to bring", trial.records],
      ["Lines that were not checked", trial.leftOut.map((l) => `${l.reason}: "${l.quote}"`)],
    ].forEach(([heading, list]) => {
      if (list.length) blocks.push({ heading, level: 3 }, { list });
    });
  });
  if (rest.length) {
    blocks.push(
      { heading: "Trials that were not checked", level: 2 },
      { list: rest.map((t) => `${t.title} (${t.id}), ${t.distance}. ${t.url}`) }
    );
  }
  return blocks;
}

const oneLine = (text) => text.replace(/\s+/g, " ").trim();
// Trial and patient text is shown as it is, never as formatting. Web addresses stay usable.
const plain = (text) =>
  oneLine(text)
    .split(/(https?:\/\/\S+)/)
    .map((part, i) => (i % 2 ? part : part.replace(/[\\`*_<>[\]]/g, "\\$&").replace(/^(#+|[-+]|\d+[.)])(?=\s)/, "\\$1")))
    .join("");

export function toMarkdown(blocks) {
  const written = blocks.map((block) => {
    if (block.heading) return `${"#".repeat(block.level)} ${plain(block.heading)}`;
    if (block.quote) return `> ${plain(block.quote)}`;
    if (block.list) return block.list.map((item) => `- ${plain(item)}`).join("\n");
    return plain(block.text);
  });
  return `${written.join("\n\n")}\n`;
}

export function download(name, type, text) {
  const url = URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
