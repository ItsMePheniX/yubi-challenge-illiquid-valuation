import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { vi } from "vitest";
import { RunProvider } from "../../src/frontend/src/lib/run";

type Handler = (req: Request, url: URL) => unknown;

export function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

/** Stub fetch with handlers keyed by "METHOD /path"; a handler is a value or a function of the request.
 * Unmatched requests get the API's structured 404. Returns the recorded requests. */
export function mockApi(handlers: Record<string, unknown>) {
  const requests: Request[] = [];
  vi.stubGlobal("fetch", vi.fn(async (req: Request) => {
    requests.push(req.clone());
    const url = new URL(req.url);
    const key = `${req.method} ${url.pathname}`;
    if (!(key in handlers)) return json(404, { code: "NOT_FOUND", message: `no handler for ${key}`, details: {} });
    const h = handlers[key];
    const body = typeof h === "function" ? await (h as Handler)(req, url) : h;
    return body instanceof Response ? body : json(200, body);
  }));
  const calls = (method: string, path: string) =>
    requests.filter((r) => r.method === method && new URL(r.url).pathname === path);
  return { requests, calls };
}

export function renderWithProviders(ui: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  return render(<QueryClientProvider client={client}><RunProvider>{ui}</RunProvider></QueryClientProvider>);
}
