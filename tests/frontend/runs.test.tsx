import { act, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, test, vi } from "vitest";
import { buildRunForm, Runs } from "../../src/frontend/src/pages/Runs";
import { RUN_ID, runDetail, runs } from "./fixtures";
import { mockApi, renderWithProviders } from "./helpers";

const base = { "GET /api/runs": runs, [`GET /api/runs/${RUN_ID}`]: runDetail };

describe("Runs", () => {
  test("buildRunForm maps a synthetic run to the API's form fields", () => {
    const fd = buildRunForm({ source: "synthetic", scenario: "credit_stress", seed: 7, n_issuers: 40, backtest: false });
    expect(Object.fromEntries(fd.entries())).toEqual({ backtest: "false", scenario: "credit_stress", seed: "7", n_issuers: "40" });
  });

  test("buildRunForm attaches uploaded files", () => {
    const f = (n: string) => new File(["x"], `${n}.csv`);
    const fd = buildRunForm({ source: "upload", bonds: f("bonds"), trades: f("trades"), gsec_curve: f("gsec_curve"), backtest: true });
    expect((fd.get("bonds") as File).name).toBe("bonds.csv");
    expect(fd.get("valuation_date")).toBeNull();
  });

  test("lists runs with rejects, and starting a run posts to the API", async () => {
    const { calls } = mockApi({ ...base, "POST /api/runs": { run_id: "NEW", state: "queued" } });
    renderWithProviders(<Runs />);
    expect(await screen.findByRole("table", { name: "Rejects" })).toHaveTextContent("negative_price");
    const user = userEvent.setup();
    await user.selectOptions(screen.getByLabelText("Scenario"), "rate_shock");
    await user.click(screen.getByRole("button", { name: "Start run" }));
    expect(await screen.findByText("Started NEW (queued).")).toBeInTheDocument();
    expect(calls("POST", "/api/runs")).toHaveLength(1);
  });

  test("the run detail panel polls while a run is running and shows it done afterwards", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let n = 0;
    const running = { ...runs[0], state: "running" };
    mockApi({
      "GET /api/runs": [running],
      [`GET /api/runs/${RUN_ID}`]: () => (n++ === 0 ? { ...runDetail, state: "running", headline: [] } : runDetail),
    });
    renderWithProviders(<Runs />);
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    await user.click(await screen.findByText(RUN_ID));
    expect(await screen.findByText("running", { selector: "b" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Use this run" })).toBeNull();
    await act(async () => { await vi.advanceTimersByTimeAsync(2100); });
    expect(await screen.findByRole("button", { name: "Use this run" })).toBeInTheDocument();
    expect(screen.getByText("done", { selector: "b" })).toBeInTheDocument();
  });
});

afterEach(() => vi.useRealTimers());
