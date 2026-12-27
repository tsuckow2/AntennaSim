import { describe, expect, it, vi } from "vitest";
import { acquireScreenWakeLock, type WakeLockEnvironment } from "../wakeLock";

function fakeEnv(overrides: Partial<WakeLockEnvironment> = {}) {
  let visible = true;
  let listener: (() => void) | null = null;
  const sentinels: { release: ReturnType<typeof vi.fn> }[] = [];
  const env: WakeLockEnvironment = {
    request: vi.fn(async () => {
      const sentinel = { release: vi.fn(async () => undefined) };
      sentinels.push(sentinel);
      return sentinel;
    }),
    isVisible: () => visible,
    onVisibilityChange: (cb) => {
      listener = cb;
      return () => {
        listener = null;
      };
    },
    ...overrides,
  };
  return {
    env,
    sentinels,
    setVisible(v: boolean) {
      visible = v;
      listener?.();
    },
    hasListener: () => listener !== null,
  };
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("acquireScreenWakeLock", () => {
  it("acquires on start and releases the sentinel on release()", async () => {
    const fake = fakeEnv();
    const handle = acquireScreenWakeLock(fake.env);
    await flush();
    expect(fake.env.request).toHaveBeenCalledTimes(1);
    handle.release();
    expect(fake.sentinels[0]!.release).toHaveBeenCalledTimes(1);
    expect(fake.hasListener()).toBe(false);
  });

  it("re-acquires after hide/show while held, not after release()", async () => {
    const fake = fakeEnv();
    const handle = acquireScreenWakeLock(fake.env);
    await flush();
    fake.setVisible(false);
    fake.setVisible(true);
    await flush();
    expect(fake.env.request).toHaveBeenCalledTimes(2);
    handle.release();
    fake.setVisible(false);
    fake.setVisible(true);
    await flush();
    expect(fake.env.request).toHaveBeenCalledTimes(2);
  });

  it("is a silent no-op when unsupported or denied", async () => {
    const unsupported = fakeEnv({ request: undefined });
    expect(() => acquireScreenWakeLock(unsupported.env).release()).not.toThrow();

    const denied = fakeEnv({
      request: vi.fn(async () => {
        throw new Error("denied");
      }),
    });
    const handle = acquireScreenWakeLock(denied.env);
    await flush();
    expect(() => handle.release()).not.toThrow();
  });

  it("does not acquire while hidden, then acquires when shown", async () => {
    const fake = fakeEnv();
    fake.setVisible(false);
    const handle = acquireScreenWakeLock(fake.env);
    await flush();
    expect(fake.env.request).not.toHaveBeenCalled();
    fake.setVisible(true);
    await flush();
    expect(fake.env.request).toHaveBeenCalledTimes(1);
    handle.release();
  });
});
