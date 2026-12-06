import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, test } from "vitest";
import { CurveExplorer } from "../../src/frontend/src/pages/CurveExplorer";
import { curve, RUN_ID, runDetail, runs } from "./fixtures";
import { mockApi, renderWithProviders } from "./helpers";

const base = { "GET /api/runs": runs, [`GET /api/runs/${RUN_ID}`]: runDetail };

describe("Curve Explorer", () => {
  test("the date slider requests the curve for that date", async () => {
    const { calls } = mockApi({ ...base, "GET /api/curve": (_req: Request, url: URL) => curve(url.searchParams.get("date") ?? "2025-12-01") });
    renderWithProviders(<CurveExplorer />);
    expect(await screen.findByText("Nelson–Siegel fit on 2025-12-01")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Curve date"), { target: { value: "0" } });
    expect(await screen.findByText("Nelson–Siegel fit on 2025-11-28")).toBeInTheDocument();
    expect(new URL(calls("GET", "/api/curve").at(-1)!.url).searchParams.get("date")).toBe("2025-11-28");
  });
});
