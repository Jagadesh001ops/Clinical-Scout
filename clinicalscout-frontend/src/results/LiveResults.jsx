import QualityPanel from "./QualityPanel";
import ResultsScreen from "./ResultsScreen";
import { describeProfile } from "./liveCase";
import useLiveRun from "./useLiveRun";
import useQuality from "./useQuality";

const NOTE =
  "Real trials from ClinicalTrials.gov, checked by AI, which can be wrong. This is not medical advice. Discuss it with a doctor.";

function LiveResults({ profile, onEdit, onExit }) {
  const { run, start, stop, check } = useLiveRun(profile);
  const quality = useQuality(profile, run.trials);
  const patient = describeProfile(profile);
  return (
    <ResultsScreen
      run={run}
      stop={stop}
      check={check}
      restart={start}
      onEdit={onEdit}
      onExit={onExit}
      patient={patient}
      quality={<QualityPanel {...quality} trials={run.trials} working={run.working} patient={patient} note={NOTE} />}
      note={NOTE}
    />
  );
}

export default LiveResults;
