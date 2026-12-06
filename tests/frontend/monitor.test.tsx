import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { MarketMonitor } from "../../src/frontend/src/pages/MarketMonitor";
import { blotter, RUN_ID, runDetail, runs } from "./fixtures";
import { mockApi, renderWithProviders } from "./helpers";

const base = { "GET /api/runs": runs, [`GET /api/runs/${RUN_ID}`]: runDetail };

describe("Market Monitor", () => {
  test("renders the blotter for the newest finished run with colour-coded widths", async () => {
    mockApi({ ...base, "GET /api/bonds": blotter });
    renderWithProviders(<MarketMonitor debounceMs={0} />);
    expect(await screen.findByText("B0001")).toBeInTheDocument();
    expect(screen.getByText("3 of 3 bonds · as of 2025-12-01")).toBeInTheDocument();
    const widths = [...document.querySelectorAll("td[data-width]")].map((td) => td.getAttribute("data-width"));
    expect(widths).toEqual(["tight", "medium", "wide"]);
  });

  test("filters, model, level and sort are sent to the API", async () => {
    const { calls } = mockApi({ ...base, "GET /api/bonds": blotter });
    renderWithProviders(<MarketMonitor debounceMs={0} />);
    await screen.findByText("B0001");
    const user = userEvent.setup();
    await user.click(within(screen.getByRole("group", { name: "Rating" })).getByRole("button", { name: "AA" }));
    await user.click(within(screen.getByRole("group", { name: "Bucket" })).getByRole("button", { name: "L3" }));
    await user.selectOptions(screen.getByLabelText("Sector"), "PSU");
    await user.click(screen.getByRole("button", { name: "C · Matrix" }));
    await user.click(screen.getByRole("button", { name: "95%" }));
    await user.click(screen.getByRole("button", { name: "Width bp" }));
    await waitFor(() => {
      const last = new URL(calls("GET", "/api/bonds").at(-1)!.url).searchParams;
      expect(last.getAll("rating")).toEqual(["AA"]);
      expect(last.getAll("bucket")).toEqual(["L3"]);
      expect(last.getAll("sector")).toEqual(["PSU"]);
      expect(last.get("model")).toBe("C");
      expect(last.get("level")).toBe("0.95");
      expect(last.get("sort")).toBe("band_width_bp");
      expect(last.get("desc")).toBe("false");
      expect(last.get("run_id")).toBe(RUN_ID);
    });
  });

  test("no finished run shows guidance instead of a blotter", async () => {
    mockApi({ "GET /api/runs": [{ ...runs[0], state: "running" }] });
    renderWithProviders(<MarketMonitor debounceMs={0} />);
    expect(await screen.findByText(/First run in progress/)).toBeInTheDocument();
  });

  test("with no run at all it says so", async () => {
    mockApi({ "GET /api/runs": [] });
    renderWithProviders(<MarketMonitor debounceMs={0} />);
    expect(await screen.findByText(/No finished run yet/)).toBeInTheDocument();
  });

  test("search is debounced and a partial blotter says so", async () => {
    const { calls } = mockApi({ ...base, "GET /api/bonds": { ...blotter, total: 865 } });
    renderWithProviders(<MarketMonitor />);
    expect(await screen.findByText(/showing first 3 of 865 bonds/)).toBeInTheDocument();
    const before = calls("GET", "/api/bonds").length;
    await userEvent.setup().type(screen.getByLabelText("Search bonds"), "abcd");
    expect(calls("GET", "/api/bonds")).toHaveLength(before);
    await waitFor(() => {
      expect(new URL(calls("GET", "/api/bonds").at(-1)!.url).searchParams.get("q")).toBe("abcd");
    });
    expect(calls("GET", "/api/bonds").length).toBe(before + 1);
  });
});
