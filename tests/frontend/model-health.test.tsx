import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { ModelHealth } from "../../src/frontend/src/pages/ModelHealth";
import { metrics, RUN_ID, runDetail, runs } from "./fixtures";
import { mockApi, renderWithProviders } from "./helpers";

const base = { "GET /api/runs": runs, [`GET /api/runs/${RUN_ID}`]: runDetail };

describe("Model Health", () => {
  test("A vs C table reflects the chosen coverage level", async () => {
    mockApi({ ...base, "GET /api/metrics": metrics });
    renderWithProviders(<ModelHealth />);
    const table = await screen.findByRole("table", { name: "A vs C" });
    expect(within(table).getByText("29.8")).toBeInTheDocument();
    expect(within(table).getByText("18.4")).toBeInTheDocument();
    expect(within(table).getByText("Coverage 90%")).toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "95%" }));
    expect(within(table).getByText("Coverage 95%")).toBeInTheDocument();
  });
});
