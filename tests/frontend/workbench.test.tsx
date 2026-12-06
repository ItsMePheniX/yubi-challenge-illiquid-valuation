import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, test } from "vitest";
import { Workbench } from "../../src/frontend/src/pages/Workbench";
import { blotter, priced, RUN_ID, runDetail, runs } from "./fixtures";
import { mockApi, renderWithProviders } from "./helpers";

const base = { "GET /api/runs": runs, [`GET /api/runs/${RUN_ID}`]: runDetail };

describe("Pricing Workbench", () => {
  test("prices the term sheet and re-prices when the rating slider moves", async () => {
    const { calls } = mockApi({
      ...base,
      "GET /api/bonds": blotter,
      "POST /api/price": async (req: Request) => priced((await req.json()).rating),
    });
    renderWithProviders(<Workbench debounceMs={0} />);
    expect(await screen.findByText("99.111")).toBeInTheDocument();
    const first = await calls("POST", "/api/price")[0].json();
    expect(first).toMatchObject({ rating: "AA", sector: "NBFC", issue_date: "2025-12-01", maturity_date: "2030-12-01", coupon_rate: 0.08, issue_size_cr: 500 });
    fireEvent.change(screen.getByLabelText("Rating"), { target: { value: "5" } });
    expect(await screen.findByText("97.555")).toBeInTheDocument();
    expect(await calls("POST", "/api/price").at(-1)!.json()).toMatchObject({ rating: "A" });
  });
});
