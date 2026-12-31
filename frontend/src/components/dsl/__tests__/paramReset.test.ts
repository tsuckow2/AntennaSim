import { describe, expect, it } from "vitest";
import { isParamModified } from "../../../utils/param-schema";
import type { ParamDefinition } from "../../../utils/param-schema";

describe("isParamModified (per-parameter reset visibility)", () => {
  it("number/int: hidden at default, shown when changed", () => {
    const def = { type: "int", default: 7, min: 0, max: 7, step: 1 } as ParamDefinition;
    expect(isParamModified(def, 7)).toBe(false);
    expect(isParamModified(def, 3)).toBe(true);
    expect(isParamModified(def, undefined)).toBe(false);
  });

  it("bool/string/enum compare by value", () => {
    expect(isParamModified({ type: "bool", default: true } as ParamDefinition, true)).toBe(false);
    expect(isParamModified({ type: "bool", default: true } as ParamDefinition, false)).toBe(true);
    expect(isParamModified({ type: "string", default: "a" } as ParamDefinition, "b")).toBe(true);
    expect(
      isParamModified(
        { type: "enum", default: "x", values: ["x", "y"] } as ParamDefinition,
        "x",
      ),
    ).toBe(false);
  });

  it("vector compares element-wise", () => {
    const def = { type: "vector", default: [1, 2, 3] } as ParamDefinition;
    expect(isParamModified(def, [1, 2, 3])).toBe(false);
    expect(isParamModified(def, [1, 2, 4])).toBe(true);
  });

  it("no default means never modified", () => {
    expect(isParamModified({ type: "number" } as ParamDefinition, 5)).toBe(false);
  });
});
