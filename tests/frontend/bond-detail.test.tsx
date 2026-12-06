import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { BondDetail } from "../../src/frontend/src/pages/BondDetail";
import { bondDetail, RUN_ID, runDetail, runs } from "./fixtures";
import { mockApi, renderWithProviders } from "./helpers";

const base = { "GET /api/runs": runs, [`GET /api/runs/${RUN_ID}`]: runDetail };

describe("Bond Detail", () => {
  test("shows term sheet, both models, drivers, peers and trades; the unit toggle switches series", async () => {
    mockApi({ ...base, "GET /api/bonds/B0001": bondDetail });
    renderWithProviders(<BondDetail bondId="B0001" />);
    expect(await screen.findByText("B0001 · ISS-B0001")).toBeInTheDocument();
    expect(screen.getByText("A · LightGBM + conformal")).toBeInTheDocument();
    expect(screen.getByText("C · Matrix baseline")).toBeInTheDocument();
    expect(screen.getByText("101.234")).toBeInTheDocument();
    expect(screen.getByText("rating_spread")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "B0002" })).toHaveAttribute("href", "#/bond/B0002");
    expect(screen.getByText("T1")).toBeInTheDocument();
    expect(screen.getByText("G-spread (bp)")).toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "Price" }));
    expect(screen.getByText("Clean price (per 100)")).toBeInTheDocument();
  });

  test("an unknown bond shows the API error", async () => {
    mockApi(base);
    renderWithProviders(<BondDetail bondId="NOPE" />);
    expect(await screen.findByRole("alert")).toHaveTextContent("NOT_FOUND");
  });
});
