import { createColumnHelper, flexRender, getCoreRowModel, useReactTable } from "@tanstack/react-table";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useMemo, useRef } from "react";
import type { BlotterRow } from "../api/client";
import { fmtBp, fmtFixed, fmtPrice, WIDTH_STYLE, widthClass, widthCuts } from "../lib/format";
import { hrefFor } from "../lib/route";

export type Sort = { key: string; desc: boolean };

const ROW_PX = 30;
const col = createColumnHelper<BlotterRow>();

// `id` doubles as the server sort key (api.service.BLOTTER_SORTS); columns without one are not sortable.
const COLUMNS = [
  col.accessor("bond_id", { header: "Bond", id: "bond_id" }),
  col.accessor("issuer_id", { header: "Issuer", id: "issuer_id" }),
  col.accessor("rating", { header: "Rating", id: "rating" }),
  col.accessor("maturity_date", { header: "Maturity", id: "maturity_date" }),
  col.accessor("last_trade_date", { header: "Last trade", id: "last_trade_date", cell: (c) => c.getValue() ?? "never" }),
  col.accessor("days_since_trade", { header: "Days since", id: "days_since_trade", cell: (c) => fmtFixed(c.getValue(), 0) }),
  col.accessor("clean_price", { header: "Model price", id: "clean_price", cell: (c) => fmtPrice(c.getValue()) }),
  col.display({
    id: "band",
    header: "Price band",
    cell: (c) => `${fmtPrice(c.row.original.price_lo)} – ${fmtPrice(c.row.original.price_hi)}`,
  }),
  col.accessor("point_spread_bp", { header: "Spread bp", id: "point_spread_bp", cell: (c) => fmtBp(c.getValue()) }),
  col.accessor("band_width_bp", { header: "Width bp", id: "band_width_bp" }),
  col.accessor("liquidity_bucket", { header: "Bucket", id: "liquidity_bucket" }),
];
const SORTABLE = new Set(COLUMNS.map((c) => c.id).filter((id) => id !== "band"));
const NUMERIC = new Set(["days_since_trade", "clean_price", "band", "point_spread_bp", "band_width_bp"]);

export function BlotterTable({ rows, sort, onSort }: { rows: BlotterRow[]; sort: Sort; onSort: (s: Sort) => void }) {
  const cuts = useMemo(() => widthCuts(rows.map((r) => r.band_width_bp)), [rows]);
  const table = useReactTable({ data: rows, columns: COLUMNS, getCoreRowModel: getCoreRowModel(), manualSorting: true });
  const scrollRef = useRef<HTMLDivElement>(null);
  const tableRows = table.getRowModel().rows;
  const virtual = useVirtualizer({
    count: tableRows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_PX,
    overscan: 15,
  });
  const items = virtual.getVirtualItems();
  const padTop = items.length ? items[0].start : 0;
  const padBottom = items.length ? virtual.getTotalSize() - items[items.length - 1].end : 0;

  return (
    <div ref={scrollRef} className="h-[65vh] overflow-auto rounded border border-slate-800">
      <table className="w-full border-collapse whitespace-nowrap text-sm">
        <thead className="sticky top-0 bg-slate-900">
          {table.getHeaderGroups().map((g) => (
            <tr key={g.id}>
              {g.headers.map((h) => {
                const id = h.column.id;
                const active = sort.key === id;
                return (
                  <th key={h.id} className={`px-2 py-2 font-medium text-slate-400 ${NUMERIC.has(id) ? "text-right" : "text-left"}`}>
                    {SORTABLE.has(id) ? (
                      <button type="button" className="hover:text-white" onClick={() => onSort({ key: id, desc: active ? !sort.desc : false })}>
                        {flexRender(h.column.columnDef.header, h.getContext())}
                        {active ? (sort.desc ? " ▼" : " ▲") : ""}
                      </button>
                    ) : (
                      flexRender(h.column.columnDef.header, h.getContext())
                    )}
                  </th>
                );
              })}
            </tr>
          ))}
        </thead>
        <tbody>
          {padTop > 0 && <tr style={{ height: padTop }} />}
          {items.map((vi) => {
            const row = tableRows[vi.index];
            return (
              <tr
                key={row.id}
                style={{ height: ROW_PX }}
                className="cursor-pointer border-t border-slate-800/60 hover:bg-slate-800/60"
                onClick={() => {
                  window.location.hash = hrefFor({ page: "bond", bondId: row.original.bond_id });
                }}
              >
                {row.getVisibleCells().map((cell) => {
                  const id = cell.column.id;
                  const width = id === "band_width_bp" ? widthClass(row.original.band_width_bp, cuts) : null;
                  return (
                    <td
                      key={cell.id}
                      data-width={width ?? undefined}
                      className={`px-2 ${NUMERIC.has(id) ? "num" : ""} ${width ? WIDTH_STYLE[width] : ""}`}
                    >
                      {id === "band_width_bp" ? fmtBp(row.original.band_width_bp) : flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </td>
                  );
                })}
              </tr>
            );
          })}
          {padBottom > 0 && <tr style={{ height: padBottom }} />}
        </tbody>
      </table>
    </div>
  );
}
