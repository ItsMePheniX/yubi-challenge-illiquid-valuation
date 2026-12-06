import { useActiveRun } from "../lib/run";
import { Empty } from "./ui";

/** Empty state for pages that need a finished run. */
export function NoRun({ hint }: { hint?: string }) {
  const { runs } = useActiveRun();
  if ((runs.data ?? []).some((r) => r.state === "queued" || r.state === "running"))
    return <Empty>First run in progress… this page fills in when it finishes.</Empty>;
  return <Empty>No finished run yet.{hint ? ` ${hint}` : ""}</Empty>;
}
