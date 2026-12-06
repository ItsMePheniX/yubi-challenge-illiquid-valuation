import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

export type Schemas = components["schemas"];
export type RunStatus = Schemas["RunStatus"];
export type RunDetail = Schemas["RunDetail"];
export type BlotterPage = Schemas["BlotterPage"];
export type BlotterRow = Schemas["BlotterRow"];
export type BondDetail = Schemas["BondDetail"];
export type BandPoint = Schemas["BandPoint"];
export type ValuationOut = Schemas["ValuationOut"];
export type TermSheet = Schemas["TermSheet"];
export type PriceOut = Schemas["PriceOut"];
export type MetricsOut = Schemas["MetricsOut"];
export type SummaryRow = Schemas["SummaryRow"];
export type CurveOut = Schemas["CurveOut"];

/** A non-2xx response, carrying the server's structured error body (spec §7: code, message, details). */
export class ApiFailure extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;

  constructor(status: number, code: string, message: string, details: Record<string, unknown> = {}) {
    super(message);
    this.name = "ApiFailure";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

// Absolute base URL and a late-bound fetch: Node's Request (used under Vitest) rejects relative URLs, and tests
// stub globalThis.fetch after this module is imported.
export const api = createClient<paths>({
  baseUrl: window.location.origin,
  fetch: (request) => globalThis.fetch(request),
});

type Result<T> = { data?: T; error?: unknown; response: Response };

/** Resolve an openapi-fetch call to its data, or throw ApiFailure with the server's error body. */
export async function unwrap<T>(call: Promise<Result<T>>): Promise<T> {
  const { data, error, response } = await call;
  if (error !== undefined || data === undefined) {
    const body = (error ?? {}) as Partial<Schemas["ErrorBody"]>;
    throw new ApiFailure(response.status, body.code ?? "HTTP_ERROR", body.message ?? response.statusText,
      (body.details ?? {}) as Record<string, unknown>);
  }
  return data;
}
