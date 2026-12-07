"use client";

import { useEffect, useState } from "react";
import {
  describeError,
  fetchValidation,
  isAbortError,
  type ValidationResponse,
  type ValidationRunRow,
} from "@/lib/api";
import { fmtBig, fmtInt, fmtPct } from "@/lib/format";

/** Ratio axis for the bar: 0 to 2x reported, so 1.0 sits in the middle. */
const AXIS_MAX = 2;

export default function ValidationPage() {
  const [data, setData] = useState<ValidationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    fetchValidation(ac.signal)
      .then(setData)
      .catch((e: unknown) => {
        if (!isAbortError(e)) setError(describeError(e));
      });
    return () => ac.abort();
  }, []);

  if (error) {
    return (
      <pre className="whitespace-pre-wrap rounded-lg border border-danger bg-danger-soft p-4 text-sm text-danger">
        {error}
      </pre>
    );
  }
  if (!data) {
    return (
      <div className="h-[420px] rounded-lg border border-dashed border-line" />
    );
  }

  const tol = data.tolerance;
  return (
    <div className="space-y-6">
      <section className="rounded-lg border border-line bg-surface p-5">
        <p className="eyebrow">Accuracy record</p>
        <p className="mt-2 text-2xl font-semibold tracking-tight">
          <span className="num">
            {data.n_within_tolerance} of {data.n_runs}
          </span>{" "}
          published runs within ±{fmtPct(tol, 0)}
        </p>
        <p className="mt-2 max-w-[70ch] text-sm text-ink-2">
          For each run the engine searches for the best parallelism config on
          the reported hardware and compares predicted GPU-hours with the
          figure the authors published. Misses stay in the table. Computed
          live by engine{" "}
          <span className="num">{data.engine_version}</span>.
        </p>
      </section>

      <section className="overflow-x-auto rounded-lg border border-line bg-surface">
        <table className="w-full min-w-[820px] text-sm">
          <thead>
            <tr className="border-b border-line text-left">
              <Th>Run</Th>
              <Th>Hardware</Th>
              <Th right>Tokens</Th>
              <Th right>Reported GPU-h</Th>
              <Th right>Predicted GPU-h</Th>
              <Th>Predicted / reported</Th>
              <Th>Verdict</Th>
            </tr>
          </thead>
          <tbody>
            {data.runs.map((r) => (
              <Row key={r.slug} r={r} tol={tol} />
            ))}
          </tbody>
        </table>
      </section>

      <section className="space-y-2 text-xs text-ink-2">
        <p className="eyebrow">Assumptions per run</p>
        <ul className="space-y-1">
          {data.runs.map((r) => (
            <li key={r.slug}>
              <span className="font-medium text-ink">{r.name}:</span> {r.notes}{" "}
              <a
                className="underline decoration-line underline-offset-2 hover:text-ink"
                href={r.source_url}
                target="_blank"
                rel="noreferrer"
              >
                source
              </a>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

function Th({ children, right }: { children: React.ReactNode; right?: boolean }) {
  return (
    <th className={`eyebrow px-3 py-2.5 ${right ? "text-right" : ""}`}>
      {children}
    </th>
  );
}

function Row({ r, tol }: { r: ValidationRunRow; tol: number }) {
  const pct = (x: number) =>
    `${(Math.min(Math.max(x, 0), AXIS_MAX) / AXIS_MAX) * 100}%`;
  return (
    <tr className="border-b border-line last:border-b-0">
      <td className="px-3 py-2.5 font-medium">{r.name}</td>
      <td className="px-3 py-2.5 text-ink-2">
        <span className="num">{fmtInt(r.n_gpus)}</span> × {r.gpu_name}
        {r.parallel && (
          <span className="num block text-xs text-ink-3">
            tp {r.parallel.tp} · pp {r.parallel.pp} · dp {r.parallel.dp}
            {r.mfu !== null && ` · MFU ${fmtPct(r.mfu)}`}
          </span>
        )}
      </td>
      <td className="num px-3 py-2.5 text-right">{fmtBig(r.total_tokens)}</td>
      <td className="num px-3 py-2.5 text-right">
        {fmtInt(r.reported_gpu_hours)}
      </td>
      <td className="num px-3 py-2.5 text-right">
        {fmtInt(r.predicted_gpu_hours)}
      </td>
      <td className="px-3 py-2.5">
        <div className="flex items-center gap-2">
          <div
            className="relative h-3 w-40 rounded-sm bg-surface-2"
            role="img"
            aria-label={`ratio ${r.ratio.toFixed(2)}, tolerance band ${(1 - tol).toFixed(2)} to ${(1 + tol).toFixed(2)}`}
          >
            <div
              className="absolute inset-y-0 bg-accent-soft"
              style={{ left: pct(1 - tol), width: pct(2 * tol) }}
            />
            <div
              className="absolute inset-y-0 w-px bg-ink-3"
              style={{ left: pct(1) }}
            />
            <div
              className={`absolute -inset-y-0.5 w-1 rounded-sm ${r.within_tolerance ? "bg-accent" : "bg-danger"}`}
              style={{ left: `calc(${pct(r.ratio)} - 2px)` }}
            />
          </div>
          <span className="num">{r.ratio.toFixed(2)}</span>
        </div>
      </td>
      <td className="px-3 py-2.5">
        <span
          className={`rounded px-1.5 py-0.5 text-xs font-medium ${
            r.within_tolerance
              ? "bg-accent-soft text-accent"
              : "bg-danger-soft text-danger"
          }`}
        >
          {r.within_tolerance ? "within" : "miss"}
        </span>
      </td>
    </tr>
  );
}
