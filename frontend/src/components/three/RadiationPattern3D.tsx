/**
 * 3D Radiation Pattern surface mesh.
 *
 * Renders the full 3D gain pattern as a spherical mesh on the fixed
 * 40 dB window below peak (see patternScale): vertex radius and color
 * both follow the window fraction, full radius / red at peak gain,
 * collapsed / dark blue at peak − 40 dB. PatternColorScale labels the
 * color scale in absolute dBi.
 */

import { useMemo, useRef, useEffect } from "react";
import {
  BufferGeometry,
  Float32BufferAttribute,
  DoubleSide,
  Color,
} from "three";
import type { Mesh } from "three";
import type { PatternData } from "../../api/nec";
import { useUIStore } from "../../stores/uiStore";
import {
  PATTERN_COLORMAP_DARK,
  PATTERN_COLORMAP_LIGHT,
  gainToPatternFraction,
  patternPeakGainDbi,
} from "./patternScale";

interface RadiationPattern3DProps {
  pattern: PatternData;
  /** Scale factor for pattern size relative to scene */
  scale?: number;
  /** Opacity (0-1) */
  opacity?: number;
  /** Whether to show wireframe overlay */
  wireframe?: boolean;
  /** Center position in Three.js coordinates [x, y, z] (antenna centroid) */
  center?: [number, number, number];
}

/** Perceptual colormap for gain: blue → cyan → green → yellow → red */
type ColormapStop = { t: number; color: Color };

const COLORMAP_DARK: ColormapStop[] = PATTERN_COLORMAP_DARK.map((s) => ({
  t: s.t,
  color: new Color(s.hex),
}));

/** Light mode: vivid, saturated colors that pop against the light background */
const COLORMAP_LIGHT: ColormapStop[] = PATTERN_COLORMAP_LIGHT.map((s) => ({
  t: s.t,
  color: new Color(s.hex),
}));

function sampleColormap(t: number, stops: ColormapStop[]): Color {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i]!;
    const b = stops[i + 1]!;
    if (clamped >= a.t && clamped <= b.t) {
      const local = (clamped - a.t) / (b.t - a.t);
      return new Color().lerpColors(a.color, b.color, local);
    }
  }
  return stops[stops.length - 1]!.color.clone();
}

export function RadiationPattern3D({
  pattern,
  scale = 5,
  opacity = 0.65,
  wireframe = false,
  center = [0, 0, 0],
}: RadiationPattern3DProps) {
  const theme = useUIStore((s) => s.theme);
  const isDark = theme === "dark";
  const colormapStops = isDark ? COLORMAP_DARK : COLORMAP_LIGHT;

  const geometry = useMemo(() => {
    const {
      gain_dbi,
      theta_start,
      theta_step,
      theta_count,
      phi_start,
      phi_step,
      phi_count,
    } = pattern;

    const peakGain = patternPeakGainDbi(pattern);
    if (peakGain === null) {
      return new BufferGeometry();
    }

    // Build vertices, colors, and indices for a sphere mesh
    const positions: number[] = [];
    const colors: number[] = [];
    const indices: number[] = [];

    for (let ti = 0; ti < theta_count; ti++) {
      for (let pi = 0; pi < phi_count; pi++) {
        const gainDb = gain_dbi[ti]?.[pi] ?? -999;

        // Fixed 40 dB window below peak (0 at/below the floor)
        const normalized = gainToPatternFraction(gainDb, peakGain);

        // Minimum radius prevents zero-area triangles at the floor
        const radius = Math.max(0.005, normalized) * scale;

        // NEC2 angles: theta from zenith (0=up, 90=horizon, 180=down)
        // phi from X axis (0=east, counterclockwise when viewed from above)
        const thetaDeg = theta_start + ti * theta_step;
        const phiDeg = phi_start + pi * phi_step;
        const thetaRad = (thetaDeg * Math.PI) / 180;
        const phiRad = (phiDeg * Math.PI) / 180;

        // NEC2 spherical to Three.js cartesian
        // NEC2: theta from +Z (up), phi from +X
        // Three.js: Y is up
        const necX = radius * Math.sin(thetaRad) * Math.cos(phiRad);
        const necY = radius * Math.sin(thetaRad) * Math.sin(phiRad);
        const necZ = radius * Math.cos(thetaRad);

        // NEC2 → Three.js coordinate swap: [necX, necZ, -necY]
        positions.push(necX, necZ, -necY);

        // Color from colormap
        const color = sampleColormap(normalized, colormapStops);
        colors.push(color.r, color.g, color.b);
      }
    }

    // Build triangle indices (connect adjacent vertices into a mesh)
    for (let ti = 0; ti < theta_count - 1; ti++) {
      for (let pi = 0; pi < phi_count - 1; pi++) {
        const a = ti * phi_count + pi;
        const b = ti * phi_count + (pi + 1);
        const c = (ti + 1) * phi_count + pi;
        const d = (ti + 1) * phi_count + (pi + 1);

        indices.push(a, b, d);
        indices.push(a, d, c);
      }
      // Wrap around phi (connect last phi to first)
      const a = ti * phi_count + (phi_count - 1);
      const b = ti * phi_count;
      const c = (ti + 1) * phi_count + (phi_count - 1);
      const d = (ti + 1) * phi_count;

      indices.push(a, b, d);
      indices.push(a, d, c);
    }

    const geo = new BufferGeometry();
    geo.setAttribute("position", new Float32BufferAttribute(positions, 3));
    geo.setAttribute("color", new Float32BufferAttribute(colors, 3));
    geo.setIndex(indices);
    // Compute smooth vertex normals for non-faceted appearance
    geo.computeVertexNormals();
    // Normalize normals to ensure consistent lighting
    const normals = geo.getAttribute("normal");
    if (normals) {
      for (let i = 0; i < normals.count; i++) {
        const nx = normals.getX(i);
        const ny = normals.getY(i);
        const nz = normals.getZ(i);
        const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 0) {
          normals.setXYZ(i, nx / len, ny / len, nz / len);
        }
      }
      normals.needsUpdate = true;
    }

    return geo;
  }, [pattern, scale, colormapStops]);

  // Tag mesh with pattern data for hover measurement
  const meshRef = useRef<Mesh>(null);
  useEffect(() => {
    if (meshRef.current) {
      meshRef.current.userData = { hoverType: "pattern", patternData: pattern };
    }
  }, [pattern]);

  if (geometry.attributes.position === undefined) {
    return null;
  }

  return (
    <group position={center}>
      {/* Solid surface */}
      {!wireframe && (
        <mesh ref={meshRef} geometry={geometry}>
          <meshPhysicalMaterial
            vertexColors
            transparent
            opacity={isDark ? opacity : Math.min(opacity + 0.15, 0.9)}
            side={DoubleSide}
            roughness={isDark ? 0.1 : 0.25}
            metalness={0}
            clearcoat={isDark ? 0 : 0.3}
            depthWrite={false}
          />
        </mesh>
      )}

      {/* Wireframe overlay or wireframe-only mode */}
      {wireframe && (
        <mesh geometry={geometry}>
          <meshBasicMaterial
            vertexColors
            wireframe
            transparent
            opacity={0.8}
            side={DoubleSide}
          />
        </mesh>
      )}
    </group>
  );
}
