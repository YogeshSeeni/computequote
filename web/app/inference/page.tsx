"use client";

import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import {
  describeError,
  estimateInfer,
  fetchPresets,
  isAbortError,
  type InferEstimate,
  type InferRequest,
  type InferResponse,
  type Precision,
  type PresetsResponse,
} from "@/lib/api";
import { fmtBig, fmtGiB, fmtInt, fmtSeconds, parseDecimal } from "@/lib/format";

/** Form fields as typed; converted to an InferRequest only in toRequest(). */
interface InferForm {
  model: string;
  gpu: string;
  n_gpus: string;
  prompt_tokens: string;
  output_tokens: string;
  precision: Precision;
  /** "" means auto */
  batch_seqs: string;
  /** percent of time replicas are busy, 1 to 100 */
  utilization_pct: string;
}

const DEFAULTS: InferForm = {
  model: "llama-3-70b",
  gpu: "h100-sxm-80gb",
  n_gpus: "8",
  prompt_tokens: "2000",
  output_tokens: "500",
  precision: "bf16",
  batch_seqs: "",
  utilization_pct: "100",
};
const KEYS = Object.keys(DEFAULTS) as (keyof InferForm)[];

function formFromQuery(q: URLSearchParams): InferForm {
  const f: InferForm = { ...DEFAULTS };
  for (const k of KEYS) {
    const v = q.get(k);
    if (v === null) continue;
    if (k === "precision") f.precision = v === "fp8" ? "fp8" : "bf16";
    else f[k] = v;
  }
  return f;
}

function queryFromForm(f: InferForm): string {
  const q = new URLSearchParams();
  for (const k of KEYS) q.set(k, f[k]);
  return q.toString();
}

function positiveInt(s: string): number | null {
  if (!/^\d+$/.test(s.trim())) return null;
  const n = Number(s);
  return n > 0 ? n : null;
}

function toRequest(f: InferForm): { req: InferRequest | null; errors: string[] } {
  const errors: string[] = [];
  const nGpus = positiveInt(f.n_gpus);
  const prompt = positiveInt(f.prompt_tokens);
  const output = positiveInt(f.output_tokens);
  const batch = f.batch_seqs.trim() === "" ? "auto" : positiveInt(f.batch_seqs);
  const utilizationPct = Number(f.utilization_pct);
  if (nGpus === null) errors.push("GPUs must be a positive whole number.");
  if (prompt === null) errors.push("Prompt tokens must be a positive whole number.");
  if (output === null) errors.push("Output tokens must be a positive whole number.");
  if (batch === null) errors.push("Concurrent sequences must be blank (auto) or a positive whole number.");
  if (!(utilizationPct > 0 && utilizationPct <= 100)) errors.push("Utilization must be between 1 and 100%.");
  if (errors.length || nGpus === null || prompt === null || output === null || batch === null) {
    return { req: null, errors };
  }
  return {
    req: {
      model: f.model,
      gpu: f.gpu,
      n_gpus: nGpus,
      prompt_tokens: prompt,
      output_tokens: output,
      precision: f.precision,
      batch_seqs: batch,
      utilization: utilizationPct / 100,
    },
    errors,
  };
}

export default function Page() {
  return (
    <Suspense fallback={<div className="h-[420px] rounded-lg border border-dashed border-line" />}>
      <InferenceCalculator />
    </Suspense>
  );
}

function InferenceCalculator() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const [form, setForm] = useState<InferForm>(() => formFromQuery(searchParams));
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const [result, setResult] = useState<InferResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    fetchPresets(ac.signal)
      .then(setPresets)
      .catch(() => undefined); // non-fatal: the selects fall back to the current slugs
    return () => ac.abort();
  }, []);

  const query = useMemo(() => queryFromForm(form), [form]);
  useEffect(() => {
    if (query === searchParams.toString()) return;
    const t = window.setTimeout(() => router.replace(`${pathname}?${query}`, { scroll: false }), 150);
    return () => window.clearTimeout(t);
  }, [query, pathname, router, searchParams]);

  const { req, errors } = useMemo(() => toRequest(form), [form]);

  const run = useCallback(async (r: InferRequest | null) => {
    if (!r) return;
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    setLoading(true);
    setError(null);
    try {
      setResult(await estimateInfer(r, ac.signal));
    } catch (e: unknown) {
      if (!isAbortError(e)) setError(describeError(e));
    } finally {
      if (abortRef.current === ac) setLoading(false);
    }
  }, []);

  const autoRun = useRef(searchParams.has("model"));
  useEffect(() => {
    if (!autoRun.current) return;
    autoRun.current = false;
    void run(req);
  }, [req, run]);

  const set = (patch: Partial<InferForm>) => setForm((f) => ({ ...f, ...patch }));
  const models = presets?.models.map((m) => ({ slug: m.slug, label: `${m.spec.name} (${fmtBig(m.spec.n_params)})` })) ?? [
    { slug: form.model, label: form.model },
  ];
  const gpus = presets?.gpus.map((g) => ({ slug: g.slug, label: g.name })) ?? [
    { slug: form.gpu, label: form.gpu },
  ];

  return (
    <div className="grid gap-6 lg:grid-cols-[360px_minmax(0,1fr)] lg:gap-8">
      <form
        className="flex min-w-0 flex-col gap-4 rounded-lg border border-line bg-surface p-4 sm:p-5 lg:sticky lg:top-6 lg:self-start"
        onSubmit={(e) => {
          e.preventDefault();
          void run(req);
        }}
        noValidate
      >
        <div className="flex items-baseline justify-between">
          <h2 className="text-base font-semibold">Serving scenario</h2>
          <span className="text-xs text-ink-3">dense decoder</span>
        </div>
        <Field id="model" label="Model">
          <select id="model" className="field" value={form.model} onChange={(e) => set({ model: e.target.value })}>
            {models.map((m) => (
              <option key={m.slug} value={m.slug}>
                {m.label}
              </option>
            ))}
          </select>
        </Field>
        <Field id="gpu" label="GPU">
          <select id="gpu" className="field" value={form.gpu} onChange={(e) => set({ gpu: e.target.value })}>
            {gpus.map((g) => (
              <option key={g.slug} value={g.slug}>
                {g.label}
              </option>
            ))}
          </select>
        </Field>
        <div className="grid grid-cols-2 gap-3">
          <Field id="n_gpus" label="GPUs">
            <input id="n_gpus" type="number" min={1} className="field" value={form.n_gpus} onChange={(e) => set({ n_gpus: e.target.value })} />
          </Field>
          <Field id="precision" label="Weights">
            <select id="precision" className="field" value={form.precision} onChange={(e) => set({ precision: e.target.value as Precision })}>
              <option value="bf16">bf16 (2 bytes)</option>
              <option value="fp8">fp8 (1 byte)</option>
            </select>
          </Field>
          <Field id="prompt_tokens" label="Prompt tokens">
            <input id="prompt_tokens" type="number" min={1} className="field" value={form.prompt_tokens} onChange={(e) => set({ prompt_tokens: e.target.value })} />
          </Field>
          <Field id="output_tokens" label="Output tokens">
            <input id="output_tokens" type="number" min={1} className="field" value={form.output_tokens} onChange={(e) => set({ output_tokens: e.target.value })} />
          </Field>
          <Field id="batch_seqs" label="Concurrent seqs" hint="blank = largest that fits">
            <input id="batch_seqs" type="number" min={1} placeholder="auto" className="field" value={form.batch_seqs} onChange={(e) => set({ batch_seqs: e.target.value })} />
          </Field>
          <Field id="utilization_pct" label="Utilization %" hint="share of time busy">
            <input id="utilization_pct" type="number" min={1} max={100} className="field" value={form.utilization_pct} onChange={(e) => set({ utilization_pct: e.target.value })} />
          </Field>
        </div>
        {errors.length > 0 && (
          <ul className="space-y-1 text-xs text-danger" role="alert">
            {errors.map((e) => (
              <li key={e}>{e}</li>
            ))}
          </ul>
        )}
        <button
          type="submit"
          disabled={req === null || loading}
          className="rounded-md bg-accent px-4 py-2.5 text-sm font-semibold text-accent-ink disabled:opacity-50"
        >
          {loading ? "Estimating…" : "Estimate serving cost"}
        </button>
        <p className="text-xs text-ink-3">
          Roofline upper bound, not validated against measured serving benchmarks. See MODELING.md §8.
        </p>
      </form>

      <div className="min-w-0 space-y-6">
        {error && (
          <pre className="whitespace-pre-wrap rounded-lg border border-danger bg-danger-soft p-4 text-sm text-danger">{error}</pre>
        )}
        {!result && !error && (
          <div className="rounded-lg border border-dashed border-line p-8 text-sm text-ink-2">
            Describe a serving workload to get replica size, latency, tokens per second and dollars per million tokens.
          </div>
        )}
        {result && <InferResults result={result} />}
      </div>
    </div>
  );
}

function Field({ id, label, hint, children }: { id: string; label: string; hint?: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="text-xs font-medium text-ink-2">
        {label}
      </label>
      {children}
      {hint && <span className="text-[11px] text-ink-3">{hint}</span>}
    </div>
  );
}

function fmtUsdPerM(s: string | null): string {
  const n = parseDecimal(s);
  if (!Number.isFinite(n)) return "–";
  return `$${n < 10 ? n.toFixed(3) : n.toFixed(2)}`;
}

function InferResults({ result }: { result: InferResponse }) {
  const { best, cost } = result;
  if (!best) {
    return (
      <section className="rounded-lg border border-danger bg-danger-soft p-5">
        <p className="text-base font-semibold text-danger">Does not fit</p>
        <p className="mt-1 text-sm text-ink-2">
          No replica size within one node can hold {result.model_name} on {fmtInt(result.n_gpus)} × {result.gpu_name}.
        </p>
        <ul className="mt-3 space-y-1 text-xs text-ink-2">
          {result.configs.map((c) => (
            <li key={c.tp} className="num">
              tp {c.tp}: {c.reason}
            </li>
          ))}
        </ul>
      </section>
    );
  }
  const tiles: [string, string, string][] = [
    ["Cheapest $/M output tokens", fmtUsdPerM(cost?.min_usd_per_million_output_tokens ?? null), cost?.median_usd_per_million_output_tokens ? `median ${fmtUsdPerM(cost.median_usd_per_million_output_tokens)}` : "no prices for this GPU"],
    ["Output tokens / s (fleet)", fmtBig(best.output_tokens_per_s_total), `${fmtBig(best.output_tokens_per_s_per_replica)} per replica`],
    ["Tokens / s per sequence", fmtBig(best.output_tokens_per_s_per_seq), `decode step ${fmtSeconds(best.decode_step_time_s)}`],
    ["Time to first token", fmtSeconds(best.time_to_first_token_s), `whole request ${fmtSeconds(best.request_time_s)}`],
    ["Replica", `${best.tp} GPU${best.tp > 1 ? "s" : ""} × ${fmtInt(best.n_replicas)}`, `${fmtInt(best.batch_seqs)} concurrent sequences (max ${fmtInt(best.max_batch_seqs)})`],
    ["Decode is bound by", best.decode_bound === "compute" ? "compute" : "memory bandwidth", `compute ${fmtSeconds(best.decode_compute_time_s)} · HBM ${fmtSeconds(best.decode_hbm_time_s)}`],
  ];
  const mem = best.memory;
  const segs: [string, number, string][] = [
    ["Weights", mem.weights_bytes, "bg-mem-weights"],
    ["KV cache", mem.kv_cache_bytes, "bg-mem-activations"],
    ["Overhead", mem.overhead_bytes, "bg-mem-overhead"],
  ];
  return (
    <>
      <section className="rounded-lg border border-accent bg-accent-soft p-5">
        <p className="text-base font-semibold text-accent">Fits</p>
        <p className="mt-1 text-sm text-ink-2">
          {result.model_name} ({fmtBig(result.n_params)} params) on {fmtInt(result.n_gpus)} × {result.gpu_name}:{" "}
          {fmtInt(result.prompt_tokens)} prompt and {fmtInt(result.output_tokens)} output tokens per request.
        </p>
      </section>

      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {tiles.map(([label, value, sub]) => (
          <div key={label} className="rounded-lg border border-line bg-surface p-4">
            <p className="eyebrow">{label}</p>
            <p className="num mt-1.5 text-xl font-medium">{value}</p>
            <p className="mt-1 text-xs text-ink-2">{sub}</p>
          </div>
        ))}
      </section>

      <section className="rounded-lg border border-line bg-surface p-4">
        <div className="flex items-baseline justify-between">
          <p className="eyebrow">Memory per GPU</p>
          <p className="num text-xs text-ink-2">
            {fmtGiB(mem.total_bytes)} of {fmtGiB(mem.capacity_bytes)}
          </p>
        </div>
        <div className="mt-3 flex h-4 overflow-hidden rounded-sm bg-surface-2">
          {segs.map(([label, bytes, cls]) => (
            <div key={label} className={cls} style={{ width: `${(bytes / mem.capacity_bytes) * 100}%` }} title={`${label} ${fmtGiB(bytes)}`} />
          ))}
        </div>
        <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-2">
          {segs.map(([label, bytes, cls]) => (
            <li key={label} className="flex items-center gap-1.5">
              <span className={`inline-block h-2.5 w-2.5 rounded-sm ${cls}`} />
              {label} <span className="num text-ink">{fmtGiB(bytes)}</span>
            </li>
          ))}
        </ul>
      </section>

      {cost && cost.by_provider.length > 0 && (
        <section className="overflow-x-auto rounded-lg border border-line bg-surface">
          <table className="w-full min-w-[560px] text-sm">
            <thead>
              <tr className="border-b border-line text-left">
                <th className="eyebrow px-3 py-2.5">Provider</th>
                <th className="eyebrow px-3 py-2.5 text-right">$/GPU-hour</th>
                <th className="eyebrow px-3 py-2.5 text-right">$/M output</th>
                <th className="eyebrow px-3 py-2.5 text-right">$/M all tokens</th>
                <th className="eyebrow px-3 py-2.5">Observed</th>
              </tr>
            </thead>
            <tbody>
              {cost.by_provider.map((r) => (
                <tr key={`${r.provider}-${r.billing}`} className="border-b border-line last:border-b-0">
                  <td className="px-3 py-2">
                    <a className="font-medium underline decoration-line underline-offset-2" href={r.source_url} target="_blank" rel="noreferrer">
                      {r.provider}
                    </a>
                    <span className="block text-xs text-ink-3">{r.billing}</span>
                  </td>
                  <td className="num px-3 py-2 text-right">${parseDecimal(r.price_usd_per_gpu_hour).toFixed(2)}</td>
                  <td className="num px-3 py-2 text-right">{fmtUsdPerM(r.usd_per_million_output_tokens)}</td>
                  <td className="num px-3 py-2 text-right">{fmtUsdPerM(r.usd_per_million_total_tokens)}</td>
                  <td className="num whitespace-nowrap px-3 py-2 text-xs text-ink-2">
                    {r.observed_date}
                    {r.is_stale && <span className="ml-1.5 rounded bg-warn-soft px-1 py-0.5 text-warn">stale</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <section className="overflow-x-auto rounded-lg border border-line bg-surface">
        <table className="w-full min-w-[560px] text-sm">
          <thead>
            <tr className="border-b border-line text-left">
              <th className="eyebrow px-3 py-2.5">Replica size</th>
              <th className="eyebrow px-3 py-2.5 text-right">Batch</th>
              <th className="eyebrow px-3 py-2.5 text-right">Tok/s per seq</th>
              <th className="eyebrow px-3 py-2.5 text-right">GPU-h per M output</th>
              <th className="eyebrow px-3 py-2.5">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {result.configs.map((c: InferEstimate) => (
              <tr key={c.tp} className="border-b border-line last:border-b-0">
                <td className="num px-3 py-2">tp {c.tp}</td>
                <td className="num px-3 py-2 text-right">{fmtInt(c.batch_seqs)}</td>
                <td className="num px-3 py-2 text-right">{c.feasible ? fmtBig(c.output_tokens_per_s_per_seq) : "–"}</td>
                <td className="num px-3 py-2 text-right">{c.feasible ? c.gpu_hours_per_million_output_tokens.toFixed(3) : "–"}</td>
                <td className="px-3 py-2 text-xs text-ink-2">{c.feasible ? (c === result.best ? "best" : "fits") : c.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <p className="num text-xs text-ink-3">engine {result.engine_version}</p>
    </>
  );
}
