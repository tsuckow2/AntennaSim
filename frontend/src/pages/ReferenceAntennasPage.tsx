/**
 * Reference Antennas page — the literature-validation catalog as a page.
 *
 * One card per catalog entry. Each modeled card's picture is the LIVE
 * ModelIR rendered by the existing three.js viewer (ModelIRPreview) —
 * the same DSL geometry the solver meshes, so the picture cannot drift
 * from what gets simulated. Gap/pending cards have no picture and no
 * Run button: nothing is fabricated to fill a gap.
 *
 * Runs go through the same in-browser path as the parametric page
 * (runBrowserFEM → FEM worker → native hcurl WASM, TypeScript fallback
 * flagged in the result). Quick mesh is the default; finer meshes are a
 * per-card opt-in. Run-all queues modeled cards SEQUENTIALLY — never
 * parallel full-mesh solves — with visible progress and a Cancel button.
 * No backend is involved: the site is statically hosted.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Navbar } from "../components/layout/Navbar";
import { ModelIRPreview } from "../components/dsl/ModelIRPreview";
import { FdtdPanel } from "../components/results/FdtdPanel";
import { executeParametricScript } from "../dsl/executor";
import type { ModelIR } from "../dsl/model-ir";
import { cancelBrowserFEM, runBrowserFEM } from "../engine/wasm";
import type { FEMProgressInfo } from "../engine/wasm";
import { FEMRunAbortedError, validateFEMSweep } from "../engine/fem";
import { formatFEMProgressDetail } from "../engine/fem-progress";
import {
  REFERENCE_ANTENNAS,
  type ReferenceAntenna,
  type ReferenceMeshOption,
} from "../data/referenceAntennas";
import { detectPhoneLike } from "../utils/mobile";
import { acquireScreenWakeLock } from "../utils/wakeLock";
import {
  deriveMeasured,
  evaluateVerdict,
  type MeasuredValues,
  type OverallVerdict,
  type VerdictRow,
} from "../utils/referenceResults";

type CardRun =
  | { status: "idle" }
  | { status: "running"; progress: FEMProgressInfo | null; startedAtMs: number }
  | {
      status: "done";
      measured: MeasuredValues;
      rows: VerdictRow[];
      verdict: OverallVerdict | null;
      engine: string;
      elapsedMs: number;
      /** Mesh preset label that produced this result. */
      meshLabel: string;
      /** True for the coarse Phone preset: rough, not literature-grade. */
      rough: boolean;
    }
  | { status: "error"; message: string };

const IDLE_RUN: CardRun = { status: "idle" };

/** Mounts the 3D preview only while the card is near the viewport, so a
 * page of cards never holds a dozen live WebGL contexts at once. */
function LazyPreview({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new IntersectionObserver(
      (entries) => setVisible(entries[0]?.isIntersecting ?? false),
      { rootMargin: "300px" },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return (
    <div ref={ref} className="h-64 w-full bg-surface rounded">
      {visible ? (
        children
      ) : (
        <div className="h-full w-full flex items-center justify-center">
          <p className="text-xs text-text-secondary">3D model loads on scroll</p>
        </div>
      )}
    </div>
  );
}

function expectedLines(entry: ReferenceAntenna): [string, string][] {
  const lines: [string, string][] = [];
  const e = entry.expected;
  if (e.f0Mhz != null) lines.push(["Resonant frequency", `${e.f0Mhz} MHz`]);
  if (e.s11Db != null) lines.push(["S11 at resonance", `${e.s11Db} dB`]);
  if (e.bandwidthMhz != null) lines.push(["−10 dB bandwidth", `${e.bandwidthMhz} MHz`]);
  if (e.rinOhms != null) lines.push(["Rin at resonance", `${e.rinOhms} Ω`]);
  if (e.gainDbi != null) lines.push(["Gain (expected only)", `${e.gainDbi} dBi`]);
  if (e.directivityDbi != null) lines.push(["Directivity (expected only)", `${e.directivityDbi} dBi`]);
  return lines;
}

function statusChip(entry: ReferenceAntenna): { label: string; className: string } {
  if (entry.status === "modeled") return { label: "Modeled", className: "text-good" };
  if (entry.status === "pending") return { label: "Pending freeze", className: "text-warning" };
  return { label: "Gap — not modeled", className: "text-bad" };
}

function verdictChip(verdict: OverallVerdict): { label: string; className: string } {
  if (verdict === "pass") return { label: "Pass", className: "text-good" };
  if (verdict === "partial") return { label: "Partial", className: "text-warning" };
  return { label: "Fail", className: "text-bad" };
}

/**
 * Running label with a ticking elapsed timer. One frequency point is
 * one blocking WASM call, so worker progress can be silent for tens
 * of minutes on a large mesh; the main-thread interval keeps the
 * label (stage, point, tet count, elapsed) visibly alive.
 */
function RunningLabel({ progress, startedAtMs }: { progress: FEMProgressInfo | null; startedAtMs: number }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [startedAtMs]);
  return (
    <span className="text-sm text-text-secondary">
      FEM run in progress — {formatFEMProgressDetail(progress, now - startedAtMs)}…
    </span>
  );
}

export function ReferenceAntennasPage() {
  const [irById, setIrById] = useState<Record<string, ModelIR | null>>({});
  const [irErrorById, setIrErrorById] = useState<Record<string, string | null>>({});
  const [paramById, setParamById] = useState<Record<string, number>>({});
  const [meshById, setMeshById] = useState<Record<string, string>>({});
  const [runById, setRunById] = useState<Record<string, CardRun>>({});
  const [queueActive, setQueueActive] = useState(false);
  const [queueCurrent, setQueueCurrent] = useState<string | null>(null);
  const cancelRequestedRef = useRef(false);

  // Latest state for the queue loop, which outlives any one render.
  const latest = useRef({ irById, meshById, paramById });
  latest.current = { irById, meshById, paramById };

  const modeled = useMemo(
    () => REFERENCE_ANTENNAS.filter((entry) => entry.status === "modeled"),
    [],
  );

  const buildIr = useCallback(async (entry: ReferenceAntenna, params?: Record<string, number>) => {
    if (!entry.dslSource) return;
    try {
      const result = await executeParametricScript(entry.dslSource, params ?? entry.dslParams);
      if (!result.ir) {
        const message = result.diagnostics[0]?.message ?? "Model failed to build";
        setIrById((prev) => ({ ...prev, [entry.id]: null }));
        setIrErrorById((prev) => ({ ...prev, [entry.id]: message }));
        return;
      }
      setIrById((prev) => ({ ...prev, [entry.id]: result.ir ?? null }));
      setIrErrorById((prev) => ({ ...prev, [entry.id]: null }));
    } catch (error) {
      setIrById((prev) => ({ ...prev, [entry.id]: null }));
      setIrErrorById((prev) => ({
        ...prev,
        [entry.id]: error instanceof Error ? error.message : String(error),
      }));
    }
  }, []);

  // Build every modeled card's geometry once on mount.
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      for (const entry of modeled) {
        if (cancelled) return;
        await buildIr(entry);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [modeled, buildIr]);

  // Phones default to the fast, rough Phone preset; Quick stays the
  // desktop default (2026-12-26: Quick on a phone outlived the screen
  // timeout and the browser closed mid-run).
  const [phoneLike] = useState(detectPhoneLike);
  const defaultMeshOption = useCallback(
    (entry: ReferenceAntenna): ReferenceMeshOption | undefined => {
      const options = entry.meshOptions ?? [];
      return (
        (phoneLike ? options.find((o) => o.id === "phone") : undefined) ?? options[0]
      );
    },
    [phoneLike],
  );

  const meshOptionFor = useCallback(
    (entry: ReferenceAntenna): ReferenceMeshOption | undefined => {
      const options = entry.meshOptions ?? [];
      return options.find((o) => o.id === meshById[entry.id]) ?? defaultMeshOption(entry);
    },
    [meshById, defaultMeshOption],
  );

  const runCard = useCallback(
    async (entry: ReferenceAntenna): Promise<void> => {
      const ir = latest.current.irById[entry.id];
      const mesh = entry.meshOptions?.find((o) => o.id === latest.current.meshById[entry.id])
        ?? defaultMeshOption(entry);
      if (!entry.sweepBand || !mesh) {
        setRunById((prev) => ({
          ...prev,
          [entry.id]: { status: "error", message: "No sweep configured for this card" },
        }));
        return;
      }
      if (!ir) {
        setRunById((prev) => ({
          ...prev,
          [entry.id]: { status: "error", message: "Model has not built yet" },
        }));
        return;
      }
      // A mesh preset may carry DSL parameter overrides (Quick coarsens
      // the substrate xy hint); rebuild the IR with them for this run.
      // The card picture keeps the default-parameter model.
      let runIr: ModelIR = ir;
      if (mesh.dslParams && entry.dslSource) {
        const paramValue = latest.current.paramById[entry.id];
        const rebuilt = await executeParametricScript(entry.dslSource, {
          ...entry.dslParams,
          ...(entry.paramSelect && paramValue !== undefined
            ? { [entry.paramSelect.key]: paramValue }
            : {}),
          ...mesh.dslParams,
        });
        if (!rebuilt.ir) {
          setRunById((prev) => ({
            ...prev,
            [entry.id]: {
              status: "error",
              message: rebuilt.diagnostics[0]?.message ?? "Model failed to build for this mesh preset",
            },
          }));
          return;
        }
        runIr = rebuilt.ir;
      }
      try {
        validateFEMSweep(entry.sweepBand.startMhz, entry.sweepBand.stopMhz, mesh.steps);
      } catch (error) {
        setRunById((prev) => ({
          ...prev,
          [entry.id]: {
            status: "error",
            message: error instanceof Error ? error.message : String(error),
          },
        }));
        return;
      }
      setRunById((prev) => ({ ...prev, [entry.id]: { status: "running", progress: null, startedAtMs: Date.now() } }));
      // Keep the screen on while solving (best-effort): a screen-off
      // browser close killed a phone run mid-sweep on 2026-12-26.
      const wakeLock = acquireScreenWakeLock();
      try {
        const result = await runBrowserFEM(
          {
            model_ir: runIr,
            start_mhz: entry.sweepBand.startMhz,
            stop_mhz: entry.sweepBand.stopMhz,
            steps: mesh.steps,
            mesh_size_m: mesh.meshSizeM,
            mesh_air_grading: mesh.airGrading,
            krylov_tolerance: mesh.krylovTolerance,
            reference_impedance_ohms: 50,
            far_field: { enabled: false },
          },
          (progress) => {
            setRunById((prev) => {
              const current = prev[entry.id];
              if (current?.status !== "running") return prev;
              return { ...prev, [entry.id]: { ...current, progress } };
            });
          },
        );
        const measured = deriveMeasured(result);
        const { rows, verdict } = evaluateVerdict(entry.expected, measured, entry.bars);
        setRunById((prev) => ({
          ...prev,
          [entry.id]: {
            status: "done",
            measured,
            rows,
            verdict,
            engine: result.engine,
            elapsedMs: result.computed_in_ms,
            meshLabel: mesh.label,
            rough: mesh.rough ?? false,
          },
        }));
      } catch (error) {
        if (cancelRequestedRef.current) {
          setRunById((prev) => ({ ...prev, [entry.id]: IDLE_RUN }));
          return;
        }
        if (error instanceof FEMRunAbortedError) {
          setRunById((prev) => ({
            ...prev,
            [entry.id]: { status: "error", message: `Run stopped: ${error.message}` },
          }));
          return;
        }
        setRunById((prev) => ({
          ...prev,
          [entry.id]: {
            status: "error",
            message: error instanceof Error ? error.message : String(error),
          },
        }));
      } finally {
        wakeLock.release();
      }
    },
    [defaultMeshOption],
  );

  const runAll = useCallback(async () => {
    cancelRequestedRef.current = false;
    setQueueActive(true);
    try {
      for (const entry of modeled) {
        if (cancelRequestedRef.current) break;
        setQueueCurrent(entry.id);
        await runCard(entry);
      }
    } finally {
      setQueueCurrent(null);
      setQueueActive(false);
    }
  }, [modeled, runCard]);

  const cancelAll = useCallback(() => {
    cancelRequestedRef.current = true;
    cancelBrowserFEM();
    setQueueCurrent(null);
    setQueueActive(false);
  }, []);

  const handleParamChange = useCallback(
    (entry: ReferenceAntenna, key: string, value: number) => {
      setParamById((prev) => ({ ...prev, [entry.id]: value }));
      setRunById((prev) => ({ ...prev, [entry.id]: IDLE_RUN }));
      void buildIr(entry, { ...(entry.dslParams ?? {}), [key]: value });
    },
    [buildIr],
  );

  const numbered = REFERENCE_ANTENNAS.filter((e) => e.kind === "numbered");
  const additional = REFERENCE_ANTENNAS.filter((e) => e.kind === "additional");

  return (
    <div className="flex flex-col h-dvh bg-background">
      <Navbar />
      <main className="flex-1 overflow-y-auto">
        <div className="max-w-5xl mx-auto px-4 py-6">
          <div className="mb-6">
            <h1 className="text-2xl font-bold text-text-primary mb-1">Reference Antennas</h1>
            <p className="text-sm text-text-secondary">
              {numbered.length} numbered antennas from the 2.4 GHz literature-validation
              report, plus {additional.length} tracked extras. Each modeled card renders
              the live model — the same DSL geometry the solver meshes — and runs it
              in your browser. Quick mesh is the desktop default and is sized
              for the browser; on a phone the default is the Phone preset —
              much coarser with far fewer sweep points, fast at the cost of
              accuracy, rough rather than literature-grade. Finer meshes are
              opt-in per card and may exceed the
              browser memory budget (the run then says so instead of failing
              obscurely). Run-all queues the modeled cards sequentially, never
              in parallel.
            </p>
          </div>

          <FdtdPanel />

          <div className="flex flex-wrap items-center gap-3 mb-6">
            <button
              type="button"
              onClick={() => void runAll()}
              disabled={queueActive}
              className="rounded-md border border-accent/40 bg-accent/10 px-4 py-2 text-sm font-medium text-accent disabled:opacity-50"
            >
              Run all modeled ({modeled.length})
            </button>
            {queueActive && (
              <>
                <button
                  type="button"
                  onClick={cancelAll}
                  className="rounded-md border border-border px-4 py-2 text-sm text-text-secondary hover:text-text-primary"
                >
                  Cancel
                </button>
                <span className="text-sm text-text-secondary">
                  Running{" "}
                  {queueCurrent
                    ? REFERENCE_ANTENNAS.find((e) => e.id === queueCurrent)?.title
                    : "…"}
                </span>
              </>
            )}
          </div>

          <div className="flex flex-col gap-6">
            {REFERENCE_ANTENNAS.map((entry) => {
              const chip = statusChip(entry);
              const run = runById[entry.id] ?? IDLE_RUN;
              const ir = irById[entry.id];
              const irError = irErrorById[entry.id];
              const mesh = meshOptionFor(entry);
              return (
                <section
                  key={entry.id}
                  className="rounded-lg border border-border bg-surface p-4"
                >
                  <div className="flex flex-wrap items-baseline justify-between gap-2 mb-1">
                    <h2 className="text-lg font-semibold text-text-primary">{entry.title}</h2>
                    <span className={`text-xs font-medium ${chip.className}`}>{chip.label}</span>
                  </div>
                  <p className="text-xs text-text-secondary mb-3">
                    {entry.source}
                    {entry.kind === "additional" ? " · Tracked extra, not one of the report's 14." : ""}
                  </p>

                  {entry.status === "modeled" ? (
                    <LazyPreview>
                      {ir ? (
                        <ModelIRPreview ir={ir} />
                      ) : (
                        <div className="h-full w-full flex items-center justify-center">
                          <p className="text-xs text-text-secondary">
                            {irError ?? "Building model…"}
                          </p>
                        </div>
                      )}
                    </LazyPreview>
                  ) : (
                    <div className="h-24 w-full bg-surface rounded border border-border flex items-center justify-center">
                      <p className="text-xs text-text-secondary px-4 text-center">
                        No model — see the gap below. Nothing is fabricated to fill it.
                      </p>
                    </div>
                  )}

                  <div className="mt-4 grid gap-4 md:grid-cols-2">
                    <div>
                      <h3 className="text-sm font-medium text-text-primary mb-1">
                        Expected (literature)
                      </h3>
                      {expectedLines(entry).length > 0 ? (
                        <dl className="text-sm">
                          {expectedLines(entry).map(([label, value]) => (
                            <div key={label} className="flex justify-between gap-2">
                              <dt className="text-text-secondary">{label}</dt>
                              <dd className="text-text-primary">{value}</dd>
                            </div>
                          ))}
                        </dl>
                      ) : (
                        <p className="text-sm text-text-secondary">
                          No single expected values are published for this antenna — see
                          notes.
                        </p>
                      )}
                    </div>
                    <div>
                      <h3 className="text-sm font-medium text-text-primary mb-1">Assumptions</h3>
                      {entry.assumptions.length > 0 ? (
                        <ul className="text-sm text-text-secondary list-disc pl-4 space-y-1">
                          {entry.assumptions.map((assumption) => (
                            <li key={assumption}>{assumption}</li>
                          ))}
                        </ul>
                      ) : (
                        <p className="text-sm text-text-secondary">None stated.</p>
                      )}
                    </div>
                  </div>

                  {entry.standingResult && (
                    <p className="mt-3 text-sm text-text-secondary border-l-2 border-warning pl-3">
                      Standing result: {entry.standingResult}
                    </p>
                  )}
                  {entry.uncertaintyNote && (
                    <p className="mt-3 text-sm text-warning border border-warning/40 rounded px-3 py-2">
                      Reference uncertain: {entry.uncertaintyNote}
                    </p>
                  )}
                  {entry.gap && (
                    <div className="mt-3 rounded border border-border px-3 py-2">
                      <p className="text-sm font-medium text-text-primary">
                        Why this card has no model or Run button
                      </p>
                      <ul className="text-sm text-text-secondary list-disc pl-4 space-y-1 mt-1">
                        {entry.gap.missing.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <details className="mt-3">
                    <summary className="text-sm text-text-secondary cursor-pointer">
                      Notes &amp; standing results
                    </summary>
                    <ul className="text-sm text-text-secondary list-disc pl-4 space-y-1 mt-2">
                      {entry.notes.map((note) => (
                        <li key={note}>{note}</li>
                      ))}
                    </ul>
                  </details>

                  {entry.status === "modeled" && entry.sweepBand && (
                    <div className="mt-4 flex flex-wrap items-center gap-3">
                      {entry.paramSelect && (
                        <label className="text-sm text-text-secondary flex items-center gap-2">
                          {entry.paramSelect.label}
                          <select
                            value={paramById[entry.id] ?? entry.paramSelect.options[0]?.value ?? 0}
                            onChange={(event) =>
                              handleParamChange(entry, entry.paramSelect!.key, Number(event.target.value))
                            }
                            disabled={queueActive || run.status === "running"}
                            className="bg-surface border border-border rounded px-2 py-1 text-sm text-text-primary"
                          >
                            {entry.paramSelect.options.map((option) => (
                              <option key={option.value} value={option.value}>
                                {option.label}
                              </option>
                            ))}
                          </select>
                        </label>
                      )}
                      <label className="text-sm text-text-secondary flex items-center gap-2">
                        Mesh
                        <select
                          value={mesh?.id ?? ""}
                          onChange={(event) =>
                            setMeshById((prev) => ({ ...prev, [entry.id]: event.target.value }))
                          }
                          disabled={queueActive || run.status === "running"}
                          className="bg-surface border border-border rounded px-2 py-1 text-sm text-text-primary"
                        >
                          {(entry.meshOptions ?? []).map((option) => (
                            <option key={option.id} value={option.id}>
                              {option.label}
                            </option>
                          ))}
                        </select>
                      </label>
                      <button
                        type="button"
                        onClick={() => void runCard(entry)}
                        disabled={queueActive || run.status === "running" || !ir}
                        className="rounded-md border border-accent/40 bg-accent/10 px-3 py-1.5 text-sm font-medium text-accent disabled:opacity-50"
                      >
                        Run
                      </button>
                      {run.status === "running" && (
                        <RunningLabel progress={run.progress} startedAtMs={run.startedAtMs} />
                      )}
                      {run.status === "error" && (
                        <span className="text-sm text-bad">{run.message}</span>
                      )}
                    </div>
                  )}

                  {run.status === "done" && (
                    <div className="mt-4">
                      <div className="flex flex-wrap items-center gap-3 mb-2">
                        <h3 className="text-sm font-medium text-text-primary">
                          Measured (this run)
                        </h3>
                        {run.verdict && !entry.uncertaintyNote && (
                          <span
                            className={`text-xs font-medium ${verdictChip(run.verdict).className}`}
                          >
                            {verdictChip(run.verdict).label}
                          </span>
                        )}
                        <span className="text-xs text-text-secondary">
                          {run.engine} · {run.meshLabel} · {(run.elapsedMs / 1000).toFixed(1)} s
                          · quick runs do not measure far-field
                        </span>
                        {run.rough && (
                          <span className="text-xs font-medium text-warning">
                            Phone preset: fast and rough — coarse mesh, few points;
                            not a literature-grade verdict.
                          </span>
                        )}
                      </div>
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="text-left text-text-secondary">
                            <th className="font-medium pr-2">Quantity</th>
                            <th className="font-medium pr-2">Expected</th>
                            <th className="font-medium pr-2">Measured</th>
                            <th className="font-medium pr-2">Δ</th>
                            <th className="font-medium">Bar</th>
                          </tr>
                        </thead>
                        <tbody>
                          {run.rows.map((row) => (
                            <tr key={row.key} className="text-text-primary">
                              <td className="pr-2">{row.label}</td>
                              <td className="pr-2">{row.expected}</td>
                              <td className="pr-2">{row.measured}</td>
                              <td className="pr-2">{row.delta}</td>
                              <td
                                className={
                                  row.outcome === "pass"
                                    ? "text-good"
                                    : row.outcome === "fail"
                                      ? "text-bad"
                                      : "text-text-secondary"
                                }
                              >
                                {row.outcome === "pass"
                                  ? "✓ pass"
                                  : row.outcome === "fail"
                                    ? "✗ fail"
                                    : "—"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>
              );
            })}
          </div>
        </div>
      </main>
    </div>
  );
}
