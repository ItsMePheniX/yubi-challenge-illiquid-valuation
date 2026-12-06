import { useState } from "react";
import { useBonds, useRunDetail, type BlotterFilters, type Model } from "../api/hooks";
import { BlotterTable, type Sort } from "../components/BlotterTable";
import { ErrorBox, Loading, Panel, Segmented } from "../components/ui";
import { fmtLevel } from "../lib/format";
import { NoRun } from "../components/NoRun";
import { useDebounced } from "../lib/useDebounced";
import { useActiveRun } from "../lib/run";

const DEFAULT_LEVELS = [0.8, 0.9, 0.95];

function toggle(list: string[], v: string): string[] {
  return list.includes(v) ? list.filter((x) => x !== v) : [...list, v];
}

function Chips({ label, options, selected, onToggle }: {
  label: string;
  options: string[];
  selected: string[];
  onToggle: (v: string) => void;
}) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap items-center gap-1">
      <span className="mr-1 text-xs text-slate-500">{label}</span>
      {options.map((o) => (
        <button
          key={o}
          type="button"
          aria-pressed={selected.includes(o)}
          onClick={() => onToggle(o)}
          className={`rounded px-2 py-0.5 text-xs ${selected.includes(o) ? "bg-sky-700 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"}`}
        >
          {o}
        </button>
      ))}
    </div>
  );
}

export function MarketMonitor({ debounceMs = 250 }: { debounceMs?: number }) {
  const { runId, runs } = useActiveRun();
  const detail = useRunDetail(runId);
  const [q, setQ] = useState("");
  const qSettled = useDebounced(q, debounceMs);
  const [ratings, setRatings] = useState<string[]>([]);
  const [sector, setSector] = useState("");
  const [buckets, setBuckets] = useState<string[]>([]);
  const [model, setModel] = useState<Model>("A");
  const [level, setLevel] = useState(0.9);
  const [sort, setSort] = useState<Sort>({ key: "bond_id", desc: false });

  const filters: BlotterFilters = {
    q: qSettled.trim() || undefined,
    rating: ratings.length ? ratings : undefined,
    sector: sector ? [sector] : undefined,
    bucket: buckets.length ? buckets : undefined,
    model,
    level,
    sort: sort.key,
    desc: sort.desc,
  };
  const bonds = useBonds(runId, filters);
  const levels = detail.data?.headline[0]?.levels.map((l) => l.level) ?? DEFAULT_LEVELS;
  const facets = bonds.data?.facets;

  if (runs.isLoading) return <Loading what="Loading runs" />;
  if (!runId) return <NoRun hint="Start one on the Runs page." />;

  return (
    <Panel
      title="Market Monitor"
      right={
        <span className="text-xs text-slate-500">
          {bonds.data
            ? bonds.data.items.length < bonds.data.total
              ? `showing first ${bonds.data.items.length} of ${bonds.data.total} bonds`
              : `${bonds.data.items.length} of ${bonds.data.total} bonds`
            : ""}
          {detail.data?.as_of ? ` · as of ${detail.data.as_of}` : ""}
        </span>
      }
    >
      <div className="mb-3 flex flex-wrap items-center gap-4">
        <input
          aria-label="Search bonds"
          placeholder="Search bond or issuer"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          className="w-56 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-sm"
        />
        <select
          aria-label="Sector"
          value={sector}
          onChange={(e) => setSector(e.target.value)}
          className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-sm"
        >
          <option value="">All sectors</option>
          {facets?.sectors.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
        <Segmented label="Model" value={model} onChange={setModel} options={[{ value: "A", label: "A · LightGBM" }, { value: "C", label: "C · Matrix" }]} />
        <Segmented label="Band level" value={level} onChange={setLevel} options={levels.map((l) => ({ value: l, label: fmtLevel(l) }))} />
      </div>
      <div className="mb-3 flex flex-wrap gap-6">
        <Chips label="Rating" options={facets?.ratings ?? []} selected={ratings} onToggle={(v) => setRatings(toggle(ratings, v))} />
        <Chips label="Bucket" options={facets?.buckets ?? []} selected={buckets} onToggle={(v) => setBuckets(toggle(buckets, v))} />
      </div>
      {bonds.error ? (
        <ErrorBox error={bonds.error} />
      ) : !bonds.data ? (
        <Loading what="Loading blotter" />
      ) : (
        <BlotterTable rows={bonds.data.items} sort={sort} onSort={setSort} />
      )}
    </Panel>
  );
}
