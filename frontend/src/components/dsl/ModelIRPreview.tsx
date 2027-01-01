/**
 * ModelIRPreview — Three.js scene that renders a ModelIR as a 3D preview.
 *
 * Coordinate mapping: IR uses Z-up (physics convention); Three.js uses Y-up.
 *   Three.js [x, y, z] ← IR [x, z, -y]
 *
 * Entities rendered:
 *   box        → translucent BoxGeometry coloured by material
 *   sheetRect  → thin PlaneGeometry oriented to the IR normal
 *   lumpedPort → small sphere at the midpoint between terminals
 *   airbox/pml → wireframe bounding box
 */

import { useEffect, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { BufferAttribute, BufferGeometry, Quaternion, Vector3 } from "three";
import type { ModelIR, Vec3 } from "../../dsl/model-ir";
import { resolveCoaxPort } from "../../dsl/model-ir";
import type { PatternData } from "../../api/nec";
import { RadiationPattern3D } from "../three/RadiationPattern3D";
import { PatternColorScale } from "../ui/ColorScale";
import { useUIStore } from "../../stores/uiStore";
import { getMaterialStyle } from "./materialStyle";
import {
  fdtdGridLinePositions,
  tetEdgePositions,
  type FDTDGridPreview,
} from "./meshView";
import { useDslStore } from "../../stores/dslStore";
import { buildFEMMesh, estimateFEMTetCount } from "../../engine/mesh";

// ---------------------------------------------------------------------------
// Coordinate helpers
// ---------------------------------------------------------------------------

function irToThree(v: Vec3): Vec3 {
  return [v[0], v[2], -v[1]];
}

function irSizeToThree(s: Vec3): Vec3 {
  return [s[0], s[2], s[1]]; // sizes are always positive — no sign flip needed
}

// ---------------------------------------------------------------------------
// Scene geometry components
// ---------------------------------------------------------------------------

function MaterialsMap({ ir }: { ir: ModelIR }) {
  const styles = useMemo(
    () => new Map(ir.materials.map((m) => [m.name, getMaterialStyle(m)])),
    [ir.materials],
  );

  return (
    <>
      {ir.entities.map((entity) => {
        const style = styles.get(entity.material) ?? { color: "#888888", opacity: 0.5, wireframe: false };
        const [r, g, b] = irToThree(entity.kind === "box" ? entity.center : entity.center);
        void r; void g; void b; // used in render below

        if (entity.kind === "box") {
          const [px, py, pz] = irToThree(entity.center);
          const [sx, sy, sz] = irSizeToThree(entity.size as Vec3);
          return (
            <mesh key={entity.id} position={[px, py, pz]}>
              <boxGeometry args={[sx, sy, sz]} />
              <meshStandardMaterial
                color={style.color}
                transparent
                opacity={style.opacity}
                depthWrite={false}
              />
            </mesh>
          );
        }

        if (entity.kind === "sheetRect") {
          const [px, py, pz] = irToThree(entity.center);
          const [w, h] = entity.size;
          // IR normal → Three.js normal
          const irN = entity.normal as Vec3;
          const threeNormal = new Vector3(irN[0], irN[2], -irN[1]).normalize();
          const defaultNormal = new Vector3(0, 0, 1);
          const quat = new Quaternion().setFromUnitVectors(defaultNormal, threeNormal);

          return (
            <mesh
              key={entity.id}
              position={[px, py, pz]}
              quaternion={[quat.x, quat.y, quat.z, quat.w]}
            >
              <planeGeometry args={[w, h]} />
              <meshStandardMaterial
                color={style.color}
                transparent
                opacity={style.opacity}
                side={2 /* DoubleSide */}
                depthWrite={false}
              />
            </mesh>
          );
        }

        return null;
      })}

      {/* Ports — lumped: positive/negative terminal markers; coax: the
          feed section below the ground plane (frame outline + pin). */}
      {ir.ports.map((port) => {
        if (port.kind === "coaxPort") {
          const spec = resolveCoaxPort(port);
          const sectionCenter: Vec3 = [spec.center[0], spec.center[1], (spec.portZ + spec.groundZ) / 2];
          const [px, py, pz] = irToThree(sectionCenter);
          const [sx, sy, sz] = irSizeToThree([spec.halfFrame * 2, spec.halfFrame * 2, spec.groundZ - spec.portZ]);
          const pinCenter: Vec3 = [spec.center[0], spec.center[1], (spec.portZ + spec.pinTopZ) / 2];
          const [qx, qy, qz] = irToThree(pinCenter);
          const [tx, ty, tz] = irSizeToThree([spec.halfPin * 2, spec.halfPin * 2, spec.pinTopZ - spec.portZ]);
          return (
            <group key={port.id}>
              <mesh position={[px, py, pz]}>
                <boxGeometry args={[sx, sy, sz]} />
                <meshStandardMaterial color="#F59E0B" transparent opacity={0.35} depthWrite={false} />
              </mesh>
              <mesh position={[qx, qy, qz]}>
                <boxGeometry args={[tx, ty, tz]} />
                <meshStandardMaterial color="#FF4444" emissive="#FF2222" emissiveIntensity={0.4} />
              </mesh>
            </group>
          );
        }
        const [positiveX, positiveY, positiveZ] = irToThree(port.positive);
        const [negativeX, negativeY, negativeZ] = irToThree(port.negative);
        return (
          <group key={port.id}>
            <mesh position={[positiveX, positiveY, positiveZ]}>
              <sphereGeometry args={[0.001, 8, 8]} />
              <meshStandardMaterial color="#FF4444" emissive="#FF2222" emissiveIntensity={0.6} />
            </mesh>
            <mesh position={[negativeX, negativeY, negativeZ]}>
              <sphereGeometry args={[0.001, 8, 8]} />
              <meshStandardMaterial color="#4488FF" emissive="#2244FF" emissiveIntensity={0.6} />
            </mesh>
          </group>
        );
      })}

      {/* Airbox / PML — wireframe */}
      <AirboxWireframe ir={ir} />
    </>
  );
}

function AirboxWireframe({ ir }: { ir: ModelIR }) {
  const { center, size } = useMemo(() => {
    if (ir.boundaries.length === 0) return { center: null, size: null };

    // Compute bounding box of all geometry entities
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let hasGeom = false;

    for (const entity of ir.entities) {
      hasGeom = true;
      if (entity.kind === "box") {
        const [cx, cy, cz] = entity.center;
        const [sx, sy, sz] = entity.size;
        minX = Math.min(minX, cx - sx / 2); maxX = Math.max(maxX, cx + sx / 2);
        minY = Math.min(minY, cy - sy / 2); maxY = Math.max(maxY, cy + sy / 2);
        minZ = Math.min(minZ, cz - sz / 2); maxZ = Math.max(maxZ, cz + sz / 2);
      } else {
        const [cx, cy, cz] = entity.center;
        minX = Math.min(minX, cx); maxX = Math.max(maxX, cx);
        minY = Math.min(minY, cy); maxY = Math.max(maxY, cy);
        minZ = Math.min(minZ, cz); maxZ = Math.max(maxZ, cz);
      }
    }

    if (!hasGeom) return { center: null, size: null };

    const padding = Math.max(...ir.boundaries.map((b) => b.padding_m));
    const irCenter: Vec3 = [
      (minX + maxX) / 2,
      (minY + maxY) / 2,
      (minZ + maxZ) / 2,
    ];
    const irSize: Vec3 = [
      maxX - minX + 2 * padding,
      maxY - minY + 2 * padding,
      maxZ - minZ + 2 * padding,
    ];

    return {
      center: irToThree(irCenter),
      size: irSizeToThree(irSize),
    };
  }, [ir]);

  if (!center || !size) return null;

  return (
    <mesh position={center}>
      <boxGeometry args={size} />
      <meshBasicMaterial color="#4466AA" wireframe transparent opacity={0.25} />
    </mesh>
  );
}

function MeshLines({ positions, color }: { positions: Float32Array; color: string }) {
  const geometry = useMemo(() => {
    const g = new BufferGeometry();
    g.setAttribute("position", new BufferAttribute(positions, 3));
    return g;
  }, [positions]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <lineSegments geometry={geometry}>
      <lineBasicMaterial color={color} transparent opacity={0.35} depthWrite={false} />
    </lineSegments>
  );
}

// ---------------------------------------------------------------------------
// Empty state
// ---------------------------------------------------------------------------

function EmptyState() {
  return (
    <mesh position={[0, 0, 0]}>
      <sphereGeometry args={[0.01, 8, 8]} />
      <meshBasicMaterial color="#444444" />
    </mesh>
  );
}

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

interface ModelIRPreviewProps {
  ir?: ModelIR;
  /** Optional far-field pattern to overlay on the antenna (NEC PatternData shape). */
  pattern?: PatternData | null;
}

export function ModelIRPreview({ ir, pattern }: ModelIRPreviewProps) {
  const theme = useUIStore((s) => s.theme);
  const bg = theme === "dark" ? "#0A0A0F" : "#E8E8ED";
  const [meshMode, setMeshMode] = useState<"off" | "fdtd" | "fem">("off");
  const fdtdControls = useDslStore((s) => s.fdtdControls);
  const femSweep = useDslStore((s) => s.femSweep);
  const [fdtdGrid, setFdtdGrid] = useState<FDTDGridPreview | null>(null);
  const [meshError, setMeshError] = useState<string | null>(null);

  // FDTD grid axes come from the Rust derivation itself (worker),
  // using the current band/cell/port controls — the drawn mesh is
  // the mesh a run would use.
  useEffect(() => {
    if (meshMode !== "fdtd" || !ir) return;
    let cancelled = false;
    const worker = new Worker(
      new URL("../../engine/wasm/worker-fdtd.ts", import.meta.url),
      { type: "module" },
    );
    worker.onmessage = (event: MessageEvent) => {
      const data = event.data as { type: string; preview?: FDTDGridPreview; message?: string };
      if (cancelled || data.type !== "grid_preview") return;
      if (data.preview) setFdtdGrid(data.preview);
      else setMeshError(data.message ?? "grid preview failed");
      worker.terminate();
    };
    worker.onerror = () => {
      if (!cancelled) setMeshError("grid preview worker failed");
      worker.terminate();
    };
    worker.postMessage({
      type: "fdtd_grid_preview",
      id: "mesh-view",
      request: {
        model_ir: ir,
        port_id: fdtdControls.portId || ir.ports[0]?.id,
        cell_size_m: fdtdControls.cellMm !== 0 ? fdtdControls.cellMm / 1000 : undefined,
        f_start_mhz: femSweep.start,
        f_stop_mhz: femSweep.stop,
        n_freq: 2,
        steps: 1,
      },
    });
    return () => {
      cancelled = true;
      worker.terminate();
    };
  }, [meshMode, ir, fdtdControls.cellMm, fdtdControls.portId, femSweep.start, femSweep.stop]);

  const fdtdLines = useMemo(
    () => (meshMode === "fdtd" && fdtdGrid ? fdtdGridLinePositions(fdtdGrid) : null),
    [meshMode, fdtdGrid],
  );

  // FEM tets are built client-side (engine/mesh.ts), so edges can
  // be drawn directly; estimate first and skip building huge meshes.
  const femLines = useMemo(() => {
    if (meshMode !== "fem" || !ir) return null;
    try {
      const tetCount = estimateFEMTetCount(ir, femSweep.mesh);
      if (tetCount > 1_200_000) {
        return { positions: null, note: `${tetCount.toLocaleString()} tets — too many to draw; coarsen FEM mesh size` };
      }
      const mesh = buildFEMMesh(ir, femSweep.mesh);
      const drawn = tetEdgePositions(mesh.vertices, mesh.tetrahedra);
      return {
        positions: drawn.positions,
        note: `${drawn.tetsTotal.toLocaleString()} tets (${drawn.tetsDrawn.toLocaleString()} drawn)`,
      };
    } catch (error) {
      return { positions: null, note: error instanceof Error ? error.message : String(error) };
    }
  }, [meshMode, ir, femSweep.mesh]);

  // Centroid and scale for the pattern overlay, from the IR entity bounds.
  const { center, scale } = useMemo(() => {
    if (!ir || ir.entities.length === 0) {
      return { center: [0, 0, 0] as [number, number, number], scale: 0.1 };
    }
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const entity of ir.entities) {
      const c = entity.center;
      // Expand by half-size to get bounds.
      let hx = 0, hy = 0, hz = 0;
      if (entity.kind === "box") {
        hx = entity.size[0] / 2; hy = entity.size[1] / 2; hz = entity.size[2] / 2;
      } else if (entity.kind === "sheetRect") {
        hx = entity.size[0] / 2; hy = entity.size[1] / 2; hz = 0;
      }
      minX = Math.min(minX, c[0] - hx); maxX = Math.max(maxX, c[0] + hx);
      minY = Math.min(minY, c[1] - hy); maxY = Math.max(maxY, c[1] + hy);
      minZ = Math.min(minZ, c[2] - hz); maxZ = Math.max(maxZ, c[2] + hz);
    }
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const cz = (minZ + maxZ) / 2;
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6);
    // IR (x,y,z) -> Three.js (x,z,-y).
    return {
      center: [cx, cz, -cy] as [number, number, number],
      scale: span * 0.6,
    };
  }, [ir]);

  return (
    <div className="w-full h-full relative">
      <Canvas
        camera={{ position: [0.25, 0.2, 0.25], fov: 50, near: 0.0001, far: 200 }}
        style={{ background: bg }}
        gl={{ antialias: true }}
      >
        <ambientLight intensity={1.2} />
        <directionalLight position={[1, 2, 1]} intensity={1.5} />
        <directionalLight position={[-1, -1, -0.5]} intensity={0.4} />

        <OrbitControls makeDefault enableDamping dampingFactor={0.1} />

        {/* Axes hint — tiny lines at origin */}
        <axesHelper args={[0.05]} />

        {ir ? <MaterialsMap ir={ir} /> : <EmptyState />}
        {fdtdLines && <MeshLines positions={fdtdLines.positions} color="#38BDF8" />}
        {femLines?.positions && <MeshLines positions={femLines.positions} color="#F59E0B" />}

        {/* Far-field pattern overlay, centered on the antenna. */}
        {pattern && (
          <RadiationPattern3D
            pattern={pattern}
            scale={scale}
            opacity={0.55}
            center={center}
          />
        )}
      </Canvas>

      {ir && (
        <div className="absolute top-2 right-2 z-10 flex flex-col items-end gap-1">
          <div className="flex rounded bg-surface/80 p-0.5" role="group" aria-label="Mesh view">
            {(["off", "fdtd", "fem"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                aria-pressed={meshMode === mode}
                onClick={() => { setMeshMode(mode); setMeshError(null); }}
                className={`rounded px-2 py-0.5 text-[10px] ${meshMode === mode ? "bg-accent text-white" : "text-text-secondary"}`}
              >
                {mode === "off" ? "Mesh off" : mode.toUpperCase()}
              </button>
            ))}
          </div>
          {meshMode === "fdtd" && (
            <span className="rounded bg-surface/80 px-2 py-1 text-[10px] text-text-secondary">
              {meshError
                ? meshError
                : fdtdGrid
                  ? `${fdtdGrid.nx}×${fdtdGrid.ny}×${fdtdGrid.nz} = ${fdtdGrid.cells.toLocaleString()} cells${fdtdLines && fdtdLines.planesDrawn < fdtdLines.planesTotal ? ` (${fdtdLines.planesDrawn}/${fdtdLines.planesTotal} planes drawn)` : ""}`
                  : "deriving grid…"}
            </span>
          )}
          {meshMode === "fem" && femLines && (
            <span className="rounded bg-surface/80 px-2 py-1 text-[10px] text-text-secondary">{femLines.note}</span>
          )}
        </div>
      )}

      {pattern && (
        <div className="absolute bottom-2 right-2 z-10">
          <PatternColorScale pattern={pattern} />
        </div>
      )}

      {ir && ir.materials.length > 0 && (
        <div className="absolute bottom-2 left-2 z-10 flex flex-col gap-0.5 rounded bg-surface/80 px-2 py-1.5 pointer-events-none">
          {ir.materials.map((m) => (
            <span key={m.name} className="flex items-center gap-1.5 text-[10px] leading-none text-text-secondary">
              <span
                className="inline-block h-2 w-2 rounded-sm"
                style={{ backgroundColor: getMaterialStyle(m).color }}
              />
              {m.name}
            </span>
          ))}
        </div>
      )}

      {!ir && (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
          <p className="text-xs text-text-secondary bg-surface/80 rounded px-3 py-1.5">
            Run the script to see a 3D preview
          </p>
        </div>
      )}
    </div>
  );
}
