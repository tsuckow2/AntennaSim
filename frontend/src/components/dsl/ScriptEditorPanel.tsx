/**
 * ScriptEditorPanel — example selector, script textarea, Run button,
 * FEM/FDTD controls, and inline diagnostics.
 *
 * The script source is kept in dslStore.  Running the script executes it in
 * a Web Worker.  Diagnostics from both the schema and model phases are shown
 * below the editor with their phase label.
 */

import { useCallback, useState } from "react";
import { Button } from "../ui/Button";
import { useDslStore } from "../../stores/dslStore";
import {
  EXAMPLE_SCRIPTS,
  exampleForSource,
  searchForExample,
} from "../../data/exampleScripts";
import {
  SNYDER_FDTD_CELLS,
  SNYDER_FDTD_CELLS_FAR_FIELD,
  type FDTDEngineChoice,
} from "../../engine/fdtd";
import {
  estimateFdtdSeconds,
  formatFdtdDuration,
  planFdtdCpuRun,
} from "../../engine/fdtd-fallback";
import type { ScriptDiagnostic } from "../../dsl/executor";
import type { IRDiagnostic } from "../../dsl/model-ir";

function isScriptDiagnostic(d: ScriptDiagnostic | IRDiagnostic): d is ScriptDiagnostic {
  return "phase" in d;
}

export function ScriptEditorPanel() {
  // Sweep/FDTD controls live in dslStore: this panel is mounted twice
  // (desktop aside + mobile sheet), and component-local state let the
  // instances diverge on the band. FDTD shares the FEM sweep's
  // start/stop MHz (the band belongs to the model, not the solver).
  const femSweep = useDslStore((s) => s.femSweep);
  const setFemSweep = useDslStore((s) => s.setFemSweep);
  const fdtd = useDslStore((s) => s.fdtdControls);
  const setFdtd = useDslStore((s) => s.setFdtdControls);
  const loadExample = useDslStore((s) => s.loadExample);
  const script = useDslStore((s) => s.script);
  const setScript = useDslStore((s) => s.setScript);
  const status = useDslStore((s) => s.status);
  const result = useDslStore((s) => s.result);
  const runError = useDslStore((s) => s.runError);
  const runScript = useDslStore((s) => s.runScript);
  const runFEM = useDslStore((s) => s.runFEM);
  const cancelFEM = useDslStore((s) => s.cancelFEM);
  const femStatus = useDslStore((s) => s.femStatus);
  const femError = useDslStore((s) => s.femError);
  const runFDTD = useDslStore((s) => s.runFDTD);
  const cancelFDTD = useDslStore((s) => s.cancelFDTD);
  const fdtdStatus = useDslStore((s) => s.fdtdStatus);
  const fdtdError = useDslStore((s) => s.fdtdError);
  const hasModel = Boolean(result?.ir);
  const ports = result?.ir?.ports ?? [];
  const webgpuAvailable = typeof navigator !== "undefined" && "gpu" in navigator;
  const fdtdOnCpu = fdtd.engine === "wasm" || (fdtd.engine === "auto" && !webgpuAvailable);
  // Pre-run estimate at a Snyder-class mesh; the worker applies the
  // CPU budget cap against the model's actual cell count. Far-field
  // widens the grid for the NTFF box, so estimate with the widened
  // count when it's on.
  const fdtdEstimateCells = fdtd.farField
    ? SNYDER_FDTD_CELLS_FAR_FIELD
    : SNYDER_FDTD_CELLS;
  const fdtdCpuPlan = planFdtdCpuRun({ cells: fdtdEstimateCells, requestedSteps: fdtd.steps });

  const handleChange = useCallback(
    (e: React.ChangeEvent<HTMLTextAreaElement>) => setScript(e.target.value),
    [setScript],
  );

  const handleRun = useCallback(() => {
    void runScript();
  }, [runScript]);

  // Example selector: loading an example replaces the source, applies
  // its suggested sweep band, and runs it. The select's value is
  // derived from source equality, so any edit flips it to "Custom".
  const currentExample = exampleForSource(script);
  const [linkCopied, setLinkCopied] = useState(false);
  const handleExampleChange = useCallback(
    (e: React.ChangeEvent<HTMLSelectElement>) => {
      const example = EXAMPLE_SCRIPTS.find((ex) => ex.id === e.target.value);
      if (!example) return;
      loadExample(example);
      // Keep the URL shareable: ?example=<id>, no reload.
      window.history.replaceState(
        null,
        "",
        `${window.location.pathname}${searchForExample(window.location.search, example.id)}${window.location.hash}`,
      );
      void runScript();
    },
    [loadExample, runScript],
  );
  const handleCopyLink = useCallback(() => {
    if (!currentExample) return;
    const url = `${window.location.origin}${window.location.pathname}${searchForExample(window.location.search, currentExample.id)}`;
    void navigator.clipboard?.writeText(url).then(() => {
      setLinkCopied(true);
      setTimeout(() => setLinkCopied(false), 2000);
    });
  }, [currentExample]);

  const isRunning = status === "running";
  const isFemRunning = femStatus === "running";
  const isFdtdRunning = fdtdStatus === "running";
  const diagnostics = result?.diagnostics ?? [];

  return (
    <div className="flex flex-col h-full">
      {/* Example selector */}
      <div className="shrink-0 px-2 pt-2">
        <div className="flex items-center justify-between">
          <span className="text-[10px] text-text-secondary">Example</span>
          {currentExample && (
            <button
              type="button"
              onClick={handleCopyLink}
              className="text-[10px] text-text-secondary hover:text-text-primary underline"
            >
              {linkCopied ? "Link copied" : "Copy link"}
            </button>
          )}
        </div>
        <label className="text-[10px] text-text-secondary">
          <select
            aria-label="Example script"
            value={currentExample?.id ?? ""}
            onChange={handleExampleChange}
            className="w-full bg-background border border-border rounded px-1 py-1 text-xs text-text-primary"
          >
            <option value="" disabled>
              Custom script
            </option>
            {EXAMPLE_SCRIPTS.map((example) => (
              <option key={example.id} value={example.id}>
                {example.label}
              </option>
            ))}
          </select>
        </label>
      </div>
      {/* Textarea */}
      <div className="flex-1 min-h-0 p-2">
        <textarea
          value={script}
          onChange={handleChange}
          spellCheck={false}
          className="w-full h-full resize-none rounded border border-border bg-background
            font-mono text-xs text-text-primary p-2 focus:outline-none
            focus:border-accent/50 leading-relaxed"
          aria-label="Script source"
        />
      </div>

      {/* Diagnostics */}
      {(diagnostics.length > 0 || runError) && (
        <div className="shrink-0 max-h-40 overflow-y-auto border-t border-border px-3 py-2 space-y-1">
          {runError && (
            <p className="text-[11px] font-mono text-swr-bad">
              <span className="font-semibold">worker:</span> {runError}
            </p>
          )}
          {diagnostics.map((d, i) => {
            if (isScriptDiagnostic(d)) {
              return (
                <p key={i} className="text-[11px] font-mono text-swr-bad">
                  <span className="text-text-secondary font-semibold">[{d.phase}]</span>{" "}
                  {d.message}
                </p>
              );
            }
            const color = d.severity === "error" ? "text-swr-bad" : "text-swr-warning";
            return (
              <p key={i} className={`text-[11px] font-mono ${color}`}>
                <span className="text-text-secondary font-semibold">[{d.severity}]</span>{" "}
                {d.path ? <span className="text-text-secondary">{d.path}: </span> : null}
                {d.message}
              </p>
            );
          })}
        </div>
      )}

      {/* Footer: status + Run button + FEM/FDTD controls. Capped and
          scrollable so the controls cannot crowd out the textarea on
          short screens (mobile bottom sheet). */}
      <div className="shrink-0 max-h-[75%] overflow-y-auto border-t border-border px-3 py-2 space-y-2">
        <div className="grid grid-cols-3 gap-1">
          <label className="text-[10px] text-text-secondary">Start MHz<input aria-label="FEM start frequency" type="number" value={femSweep.start} onChange={(event) => setFemSweep({ ...femSweep, start: Number(event.target.value) })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs" /></label>
          <label className="text-[10px] text-text-secondary">Stop MHz<input aria-label="FEM stop frequency" type="number" value={femSweep.stop} onChange={(event) => setFemSweep({ ...femSweep, stop: Number(event.target.value) })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs" /></label>
          <label className="text-[10px] text-text-secondary">Points<input aria-label="FEM sweep points" type="number" min={1} max={201} value={femSweep.steps} onChange={(event) => setFemSweep({ ...femSweep, steps: Number(event.target.value) })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs" /></label>
          <label className="text-[10px] text-text-secondary">Mesh m<input aria-label="FEM mesh size" type="number" min={0.000001} step={0.0001} value={femSweep.mesh} onChange={(event) => setFemSweep({ ...femSweep, mesh: Number(event.target.value) })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs" /></label>
          <label className="text-[10px] text-text-secondary">Z0 ohms<input aria-label="FEM reference impedance" type="number" min={0.001} step={1} value={femSweep.z0} onChange={(event) => setFemSweep({ ...femSweep, z0: Number(event.target.value) })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs" /></label>
          <label className="text-[10px] text-text-secondary">Port<select aria-label="FEM port" value={femSweep.portId || ports[0]?.id || ""} onChange={(event) => setFemSweep({ ...femSweep, portId: event.target.value })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs"><option value="" disabled>Select port</option>{ports.map((port) => <option key={port.id} value={port.id}>{port.id}</option>)}</select></label>
        </div>
        <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] text-text-secondary font-mono">
          {status === "idle" && "Ready"}
          {status === "running" && "Running…"}
          {status === "success" && (
            <span className="text-emerald-400">✓ Success</span>
          )}
          {status === "error" && (
            <span className="text-swr-bad">✗ Error</span>
          )}
        </span>
        <div className="flex gap-2">
          <Button size="sm" onClick={handleRun} loading={isRunning} disabled={isRunning}>Run</Button>
          {isFemRunning ? (
            <Button size="sm" variant="danger" onClick={cancelFEM}>Cancel FEM</Button>
          ) : (
            <Button size="sm" variant="secondary" disabled={!hasModel || isRunning || ports.length === 0} onClick={() => void runFEM({ start_mhz: femSweep.start, stop_mhz: femSweep.stop, steps: femSweep.steps, mesh_size_m: femSweep.mesh, reference_impedance_ohms: femSweep.z0, port_id: femSweep.portId || ports[0]?.id })}>Run FEM</Button>
          )}
        </div>
        </div>
        {femStatus === "cancelled" && <p className="text-[11px] text-text-secondary">FEM run cancelled; previous result is stale.</p>}
        {femError && <p className="text-[11px] text-swr-bad">{femError}</p>}

        {/* FDTD controls: band shared with the FEM sweep above. */}
        <div className="border-t border-border pt-2 space-y-2">
          <p className="text-[10px] font-semibold text-text-secondary uppercase tracking-wider">FDTD <span className="normal-case font-normal">(shares Start/Stop MHz above)</span></p>
          <div className="grid grid-cols-3 gap-1">
            <label className="text-[10px] text-text-secondary">Points<input aria-label="FDTD frequency points" type="number" min={1} max={2001} value={fdtd.points} onChange={(event) => setFdtd({ ...fdtd, points: Number(event.target.value) })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs" /></label>
            <label className="text-[10px] text-text-secondary">Steps<input aria-label="FDTD time steps" type="number" min={1} step={1000} value={fdtd.steps} onChange={(event) => setFdtd({ ...fdtd, steps: Number(event.target.value) })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs" /></label>
            <label className="text-[10px] text-text-secondary">Engine<select aria-label="FDTD engine" value={fdtd.engine} onChange={(event) => setFdtd({ ...fdtd, engine: event.target.value as FDTDEngineChoice })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs"><option value="auto">Auto (WebGPU, else CPU)</option><option value="webgpu">WebGPU only</option><option value="wasm">CPU WASM only</option></select></label>
            <label className="text-[10px] text-text-secondary">Cell mm (0=auto)<input aria-label="FDTD cell size mm" type="number" min={0} step={0.1} value={fdtd.cellMm} onChange={(event) => setFdtd({ ...fdtd, cellMm: Number(event.target.value) })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs" /></label>
            <label className="text-[10px] text-text-secondary">Port<select aria-label="FDTD port" value={fdtd.portId || ports[0]?.id || ""} onChange={(event) => setFdtd({ ...fdtd, portId: event.target.value })} className="w-full bg-background border border-border rounded px-1 py-1 text-xs"><option value="" disabled>Select port</option>{ports.map((port) => <option key={port.id} value={port.id}>{port.id}</option>)}</select></label>
            <div className="flex items-end">
              {isFdtdRunning ? (
                <Button size="sm" variant="danger" onClick={cancelFDTD}>Cancel FDTD</Button>
              ) : (
                <Button size="sm" variant="secondary" disabled={!hasModel || isRunning || ports.length === 0} onClick={() => void runFDTD({ start_mhz: femSweep.start, stop_mhz: femSweep.stop, points: fdtd.points, steps: fdtd.steps, engine: fdtd.engine, cell_size_m: fdtd.cellMm !== 0 ? fdtd.cellMm / 1000 : undefined, port_id: fdtd.portId || ports[0]?.id, far_field: fdtd.farField })}>Run FDTD</Button>
              )}
            </div>
          </div>
          <label className="flex items-center gap-1.5 text-[11px] text-text-secondary">
            <input aria-label="FDTD far-field pattern" type="checkbox" checked={fdtd.farField} onChange={(event) => setFdtd({ ...fdtd, farField: event.target.checked })} />
            Far-field pattern (NTFF at band centre, overlaid on the 3D view)
          </label>
          {fdtdOnCpu ? (
            <p className="text-[11px] text-swr-warning">
              CPU stepping at a Snyder-class mesh: {fdtd.steps.toLocaleString()} steps
              would take ~{formatFdtdDuration(fdtdCpuPlan.requestedEstimatedSeconds)}
              {fdtdCpuPlan.capped
                ? `, so the CPU budget caps the record (~30 min estimated, actual cap from the model's cell count); short-record S11/bandwidth are approximate, and an uncapped re-run is offered after.`
                : "."}
              {fdtd.engine === "auto" && !webgpuAvailable ? " This browser does not expose WebGPU, so Auto falls back to the CPU path (labelled on the result)." : ""}
            </p>
          ) : (
            <p className="text-[11px] text-text-secondary">
              Estimated WebGPU time at a Snyder-class mesh: ~{formatFdtdDuration(estimateFdtdSeconds(fdtdEstimateCells, fdtd.steps, "fdtd-webgpu", fdtd.farField))} for {fdtd.steps.toLocaleString()} steps (hardware varies{fdtd.farField ? "; includes far-field accumulation" : ""}).
            </p>
          )}
          {fdtdStatus === "cancelled" && <p className="text-[11px] text-text-secondary">FDTD run cancelled; last provisional result is stale.</p>}
          {fdtdError && fdtdStatus !== "cancelled" && <p className="text-[11px] text-swr-bad">{fdtdError}</p>}
        </div>
      </div>
    </div>
  );
}
