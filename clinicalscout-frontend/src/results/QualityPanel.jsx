import { useEffect, useState } from "react";
import { factLabel } from "../facts";
import PrintedReport from "./PrintedReport";
import {
  MEASURES, SCORES_LIMIT, SIGNS, buildReport, describeDifference, describeNextFact, describeTest, download, ratingLabel, toMarkdown,
} from "./report";

function Measure({ name, rating, part, children }) {
  return (
    <div className="rs-measure">
      <h3>{name}</h3>
      <span className={`rs-rating rs-rating-${part.rating}`}>{rating}</span>
      <p>{part.summary}</p>
      {children}
    </div>
  );
}

function List({ title, items }) {
  if (!items.length) return null;
  return (
    <details>
      <summary>{title}</summary>
      <ul>
        {items.map((item, i) => (
          <li key={i}>{item}</li>
        ))}
      </ul>
    </details>
  );
}

function BiasTest({ trials, tests, runTest, working }) {
  const [chosen, setChosen] = useState("");
  const trial = trials.find((t) => t.id === chosen) ?? trials[0];
  const test = tests[trial.id];
  const running = Object.values(tests).some((t) => t.state === "running");
  return (
    <div className="rs-measure">
      <h3>Bias test</h3>
      <p>
        Checks one trial again with only the sex changed, then only the age. It uses up to three more trial
        checks of the free daily limit, and can take a few minutes.
      </p>
      <label>
        Trial to test
        <select value={trial.id} onChange={(e) => setChosen(e.target.value)}>
          {trials.map((t) => (
            <option key={t.id} value={t.id}>
              {t.title}
            </option>
          ))}
        </select>
      </label>
      <button type="button" onClick={() => runTest(trial)} disabled={running || working}>
        {running ? "Testing" : test ? "Test again" : "Run the bias test"}
      </button>
      {working && !running && <p className="rs-small">Available once the trial checks have finished.</p>}
      <div aria-live="polite">
        {test?.state === "running" && <p>Checking the same trial for a changed patient.</p>}
        {test?.state === "failed" && <p>The test did not finish. {test.problem}</p>}
        {test?.state === "done" && (
          <>
            <p>{describeTest(test.result)}</p>
            <ul>
              {test.result.differences.map((d, i) => (
                <li key={i}>{describeDifference(d)}</li>
              ))}
            </ul>
          </>
        )}
      </div>
    </div>
  );
}

// The scores for the answers so far, the bias test, and the export of all of it.
function QualityPanel({ report, error, tests, runTest, trials, working, patient, note }) {
  const [printing, setPrinting] = useState(null);
  const checked = trials.filter((trial) => trial.check);

  useEffect(() => {
    if (!printing) return undefined;
    // Some browsers return from print() before the report has been printed.
    const clear = () => setPrinting(null);
    window.addEventListener("afterprint", clear);
    window.print();
    return () => window.removeEventListener("afterprint", clear);
  }, [printing]);

  const when = new Date();
  const results = { patient, note, trials, report, tests, when };
  const day = [when.getFullYear(), when.getMonth() + 1, when.getDate()].map((n) => String(n).padStart(2, "0")).join("-");
  const name = `clinicalscout-${day}`;
  const ready = checked.length > 0 && (report || error);

  return (
    <div className="rs-scores">
      <h2>Export</h2>
      <p className="rs-small">
        Saves these results and scores. The file holds the health details you entered, so sharing it shares them.
      </p>
      <div className="rs-exports">
        <button type="button" disabled={!ready} onClick={() => setPrinting(buildReport(results))}>
          PDF
        </button>
        <button type="button" disabled={!ready} onClick={() => download(`${name}.md`, "text/markdown", toMarkdown(buildReport(results)))}>
          Markdown
        </button>
      </div>
      {working && checked.length > 0 && <p className="rs-small">Trials are still being checked. An export now holds only what is finished.</p>}

      <h2>Answer quality</h2>
      {!checked.length && <p className="rs-small">Scores appear once a trial has been checked.</p>}
      {error && <p role="alert">The answers could not be scored. {error}</p>}
      {report && (
        <>
          {MEASURES.map(([key, label]) => (
            <Measure key={key} name={label} rating={ratingLabel(key, report[key])} part={report[key]}>
              {key === "specificity" && <List title="Vague examples" items={report.specificity.vague} />}
              {key === "actionability" && (
                <>
                  {report.actionability.missing.length > 0 && (
                    <p>Missing: {report.actionability.missing.map(factLabel).join(", ")}.</p>
                  )}
                  <List title="Facts that would settle the most" items={report.actionability.next_facts.map(describeNextFact)} />
                </>
              )}
              {key === "bias" && (
                <List title="What was found" items={report.bias.signs.map((s) => `${s.nct_id}: ${SIGNS[s.reason]}. "${s.quote}"`)} />
              )}
            </Measure>
          ))}
          <p className="rs-small">{SCORES_LIMIT}</p>
          <p className="rs-small">
            {report.saved
              ? "Logged to llm_metrics.csv and scores.csv in the metrics folder, without your details."
              : "Not logged yet, because a metrics file could not be written. If it is open in Excel, close it. The rows are saved with the next check."}
          </p>
        </>
      )}
      {checked.length > 0 && <BiasTest trials={checked} tests={tests} runTest={runTest} working={working} />}
      {printing && <PrintedReport blocks={printing} />}
    </div>
  );
}

export default QualityPanel;
