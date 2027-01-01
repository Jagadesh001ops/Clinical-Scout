import { useEffect, useMemo, useRef, useState } from "react";
import { explain, scoreAnswers, testBias } from "../api";

// Scores the answers each time another trial is checked. Scoring uses none of the model allowance.
// The bias test does, so it runs only when asked.
export default function useQuality(profile, trials) {
  const [scored, setScored] = useState({ report: null, error: null });
  const [tests, setTests] = useState({}); // By trial id: { state: running, done or failed, result, problem }
  const running = useRef(null);

  const checks = useMemo(() => trials.filter((trial) => trial.check).map((trial) => trial.check), [trials]);

  useEffect(() => {
    // An old score must never stand beside newer answers.
    setScored({ report: null, error: null });
    if (!checks.length) {
      running.current?.abort();
      setTests({});
      return undefined;
    }
    const mine = new AbortController();
    scoreAnswers(profile, checks, mine.signal)
      .then((report) => !mine.signal.aborted && setScored({ report, error: null }))
      .catch((error) => !mine.signal.aborted && setScored({ report: null, error: explain(error) }));
    return () => mine.abort();
  }, [checks, profile]);

  useEffect(() => () => running.current?.abort(), []);

  const runTest = async (trial) => {
    const mine = new AbortController();
    running.current = mine;
    const save = (test) => !mine.signal.aborted && setTests((all) => ({ ...all, [trial.id]: test }));
    save({ state: "running" });
    try {
      save({ state: "done", result: await testBias(profile, trial.check, mine.signal) });
    } catch (error) {
      save({ state: "failed", problem: explain(error) });
    }
  };

  return { ...scored, tests, runTest };
}
