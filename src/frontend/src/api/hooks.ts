import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, unwrap, type TermSheet } from "./client";

export type Model = "A" | "C";

export type BlotterFilters = {
  q?: string;
  rating?: string[];
  sector?: string[];
  bucket?: string[];
  model: Model;
  level: number;
  sort: string;
  desc: boolean;
};

const BLOTTER_PAGE_SIZE = 1000; // the API maximum; the blotter virtualizes rows client-side

export function useRuns() {
  return useQuery({
    queryKey: ["runs"],
    queryFn: () => unwrap(api.GET("/api/runs")),
    // Poll while a run is queued or running so the Runs page and the run picker update by themselves.
    refetchInterval: (query) =>
      (query.state.data ?? []).some((r) => r.state === "queued" || r.state === "running") ? 2000 : false,
  });
}

export function useRunDetail(runId: string | undefined) {
  return useQuery({
    queryKey: ["run", runId],
    enabled: !!runId,
    queryFn: () => unwrap(api.GET("/api/runs/{run_id}", { params: { path: { run_id: runId! } } })),
    // Keep the detail panel in step with the (polling) run list while the run is still in flight.
    refetchInterval: (query) =>
      query.state.data?.state === "queued" || query.state.data?.state === "running" ? 2000 : false,
  });
}

export function useBonds(runId: string | undefined, filters: BlotterFilters) {
  return useQuery({
    queryKey: ["bonds", runId, filters],
    enabled: !!runId,
    placeholderData: keepPreviousData,
    queryFn: () =>
      unwrap(api.GET("/api/bonds", {
        params: { query: { run_id: runId, ...filters, page: 1, page_size: BLOTTER_PAGE_SIZE } },
      })),
  });
}

/** Rating, sector and bucket facets of a run (a one-row blotter page). */
export function useFacets(runId: string | undefined) {
  return useQuery({
    queryKey: ["facets", runId],
    enabled: !!runId,
    queryFn: async () =>
      (await unwrap(api.GET("/api/bonds", { params: { query: { run_id: runId, page_size: 1 } } }))).facets,
  });
}

export function useBond(runId: string | undefined, bondId: string) {
  return useQuery({
    queryKey: ["bond", runId, bondId],
    enabled: !!runId,
    queryFn: () =>
      unwrap(api.GET("/api/bonds/{bond_id}", { params: { path: { bond_id: bondId }, query: { run_id: runId } } })),
  });
}

export function usePrice(runId: string | undefined, termSheet: TermSheet | null) {
  return useQuery({
    queryKey: ["price", runId, termSheet],
    enabled: !!runId && termSheet !== null,
    placeholderData: keepPreviousData,
    queryFn: () => unwrap(api.POST("/api/price", { params: { query: { run_id: runId } }, body: termSheet! })),
  });
}

export function useMetrics(runId: string | undefined) {
  return useQuery({
    queryKey: ["metrics", runId],
    enabled: !!runId,
    queryFn: () => unwrap(api.GET("/api/metrics", { params: { query: { run_id: runId } } })),
  });
}

export function useCurve(runId: string | undefined, date: string | undefined) {
  return useQuery({
    queryKey: ["curve", runId, date],
    enabled: !!runId,
    placeholderData: keepPreviousData,
    queryFn: () => unwrap(api.GET("/api/curve", { params: { query: { run_id: runId, date } } })),
  });
}

export function useCreateRun() {
  const qc = useQueryClient();
  return useMutation({
    // Multipart body built by buildRunForm; openapi-fetch passes FormData through and lets the browser set the
    // multipart boundary.
    mutationFn: (form: FormData) => unwrap(api.POST("/api/runs", { body: form as never })),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["runs"] }),
  });
}
