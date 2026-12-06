import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Fragment, useState } from "react";
import { ApiFailure } from "./api/client";
import { Layout } from "./components/Layout";
import { useRoute } from "./lib/route";
import { RunProvider, useActiveRun } from "./lib/run";
import { BondDetail } from "./pages/BondDetail";
import { CurveExplorer } from "./pages/CurveExplorer";
import { MarketMonitor } from "./pages/MarketMonitor";
import { ModelHealth } from "./pages/ModelHealth";
import { Runs } from "./pages/Runs";
import { Workbench } from "./pages/Workbench";

function Pages() {
  const route = useRoute();
  const { runId } = useActiveRun();
  // Keyed by run so page-local state (date, level, sector, filters) resets when the active run changes.
  return (
    <Layout route={route}>
     <Fragment key={runId ?? "none"}>
      {route.page === "monitor" && <MarketMonitor />}
      {route.page === "bond" && <BondDetail bondId={route.bondId} />}
      {route.page === "workbench" && <Workbench />}
      {route.page === "health" && <ModelHealth />}
      {route.page === "curve" && <CurveExplorer />}
      {route.page === "runs" && <Runs />}
     </Fragment>
    </Layout>
  );
}

export function App({ client }: { client?: QueryClient }) {
  const [qc] = useState(() => client ?? new QueryClient({
    defaultOptions: {
      // Client errors (4xx: unknown bond, run not ready, bad input) are answers, not glitches: show them at once.
      queries: { staleTime: 30_000, retry: (failures, error) => !(error instanceof ApiFailure && error.status < 500) && failures < 2 },
    },
  }));
  return (
    <QueryClientProvider client={qc}>
      <RunProvider>
        <Pages />
      </RunProvider>
    </QueryClientProvider>
  );
}
