import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test } from "vitest";
import { App } from "../../src/frontend/src/App";
import { curve, RUN_ID, runDetail, runs } from "./fixtures";
import { mockApi } from "./helpers";

const RUN_2 = "20261205T130000000000-def456";
const twoRuns = [runs[0], { ...runs[0], run_id: RUN_2 }];

describe("switching the active run", () => {
  beforeEach(() => { window.location.hash = "#/curve"; });
  afterEach(() => { window.location.hash = ""; });

  test("resets page-local state, so the new run's curve is requested without the old date", async () => {
    const { calls } = mockApi({
      "GET /api/runs": twoRuns,
      [`GET /api/runs/${RUN_ID}`]: runDetail,
      [`GET /api/runs/${RUN_2}`]: { ...runDetail, run_id: RUN_2 },
      "GET /api/curve": (_req: Request, url: URL) => curve(url.searchParams.get("date") ?? "2025-12-01"),
    });
    render(<App />);
    expect(await screen.findByText("Nelson–Siegel fit on 2025-12-01")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Curve date"), { target: { value: "0" } });
    expect(await screen.findByText("Nelson–Siegel fit on 2025-11-28")).toBeInTheDocument();
    await act(async () => { fireEvent.change(screen.getByLabelText("Active run"), { target: { value: RUN_2 } }); });
    await waitFor(() => {
      const last = new URL(calls("GET", "/api/curve").at(-1)!.url).searchParams;
      expect(last.get("run_id")).toBe(RUN_2);
      expect(last.get("date")).toBeNull();
    });
    expect(await screen.findByText("Nelson–Siegel fit on 2025-12-01")).toBeInTheDocument();
  });
});
