import { describe, expect, it } from "vitest";
import {
  FEM_LARGE_MESH_TETS,
  FEM_POINT_TIMEOUT_MS,
  femTimeoutMessage,
  formatFEMElapsed,
  formatFEMProgressDetail,
} from "../fem-progress";

// Regression (2027-01-01): the 918.5 MHz air-gapped example (475,068
// graded tets at its suggested mesh) sat on a generic label for its
// whole first point — the old UI only showed the point when
// pointIndex > 0, i.e. after a point had finished — and the 15-minute
// watchdog then killed the legitimately long solve with a generic
// "timed out after 15 minutes without progress".
describe("FEM progress label", () => {
  it("shows the first point while it is solving (pointIndex 0)", () => {
    expect(
      formatFEMProgressDetail(
        { pointIndex: 0, pointsTotal: 1, stage: "solving", tetCount: 475_068 },
        42_000,
      ),
    ).toBe(
      "solving point 1 of 1 · 475,068 tets · elapsed 0:42 · " +
        "large mesh — a point may take tens of minutes",
    );
  });

  it("labels loading and meshing, with the tet count once known", () => {
    expect(
      formatFEMProgressDetail({ pointIndex: 0, pointsTotal: 5, stage: "loading-native" }, 0),
    ).toBe("loading solver · elapsed 0:00");
    expect(
      formatFEMProgressDetail(
        { pointIndex: 0, pointsTotal: 5, stage: "meshing", tetCount: 475_068 },
        65_000,
      ),
    ).toContain("meshing · 475,068 tets · elapsed 1:05");
    expect(formatFEMProgressDetail(null, 3_000)).toBe("starting · elapsed 0:03");
  });

  it("never shows a point past the total after the last point", () => {
    expect(
      formatFEMProgressDetail({ pointIndex: 5, pointsTotal: 5, stage: "solving" }),
    ).toBe("solving point 5 of 5");
    expect(
      formatFEMProgressDetail({ pointIndex: 2, pointsTotal: 5, stage: "solving", tetCount: 12_000 }),
    ).toBe("solving point 3 of 5 · 12,000 tets");
  });

  it("warns only above the large-mesh threshold", () => {
    const at = formatFEMProgressDetail({
      pointIndex: 0, pointsTotal: 1, stage: "solving", tetCount: FEM_LARGE_MESH_TETS,
    });
    expect(at).not.toContain("large mesh");
    const above = formatFEMProgressDetail({
      pointIndex: 0, pointsTotal: 1, stage: "solving", tetCount: FEM_LARGE_MESH_TETS + 1,
    });
    expect(above).toContain("large mesh — a point may take tens of minutes");
  });

  it("formats elapsed as m:ss, then h:mm:ss", () => {
    expect(formatFEMElapsed(0)).toBe("0:00");
    expect(formatFEMElapsed(9_999)).toBe("0:09");
    expect(formatFEMElapsed(15 * 60_000)).toBe("15:00");
    expect(formatFEMElapsed(3_661_000)).toBe("1:01:01");
  });
});

describe("FEM watchdog", () => {
  it("allows 60 minutes for a single blocking point", () => {
    expect(FEM_POINT_TIMEOUT_MS).toBe(60 * 60 * 1000);
  });

  it("timeout message names the last stage, point, and tet count", () => {
    const message = femTimeoutMessage(FEM_POINT_TIMEOUT_MS, {
      pointIndex: 0,
      pointsTotal: 1,
      stage: "solving",
      tetCount: 475_068,
    });
    expect(message).toContain("timed out after 60 minutes without progress");
    expect(message).toContain("last stage: solving point 1 of 1, 475,068 tets");
    expect(message).toContain("coarser mesh");
  });

  it("timeout message handles meshing and no progress at all", () => {
    expect(
      femTimeoutMessage(FEM_POINT_TIMEOUT_MS, {
        pointIndex: 0, pointsTotal: 3, stage: "meshing", tetCount: 530_334,
      }),
    ).toContain("last stage: meshing, 530,334 tets");
    expect(femTimeoutMessage(FEM_POINT_TIMEOUT_MS, undefined)).toContain(
      "no progress was reported",
    );
  });
});
