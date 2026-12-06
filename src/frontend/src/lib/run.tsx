import { createContext, useContext, useState, type ReactNode } from "react";
import { useRuns } from "../api/hooks";

type RunChoice = { chosen: string | null; choose: (runId: string | null) => void };

const RunContext = createContext<RunChoice>({ chosen: null, choose: () => {} });

export function RunProvider({ children }: { children: ReactNode }) {
  const [chosen, choose] = useState<string | null>(null);
  return <RunContext.Provider value={{ chosen, choose }}>{children}</RunContext.Provider>;
}

/** The run every page reads: the user's choice if it is finished, else the newest finished run. Every query gets
 * an explicit run_id, so cached data never silently switches runs. */
export function useActiveRun() {
  const { chosen, choose } = useContext(RunContext);
  const runs = useRuns();
  const done = (runs.data ?? []).filter((r) => r.state === "done");
  const runId = chosen !== null && done.some((r) => r.run_id === chosen) ? chosen : done[0]?.run_id;
  return { runId, choose, runs };
}
