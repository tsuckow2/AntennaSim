/**
 * Screen wake lock for long in-browser solver runs (2026-12-26: a phone
 * FEM run died when the screen went off and the browser closed).
 *
 * Best-effort only: unsupported browser, denied permission, or a
 * hidden document all resolve to a no-op handle — a run must never
 * fail because the wake lock did. While held, the lock is re-acquired
 * on visibilitychange (the browser auto-releases it when the page is
 * hidden); release() stops re-acquiring and drops the sentinel.
 */

export interface WakeLockSentinelLike {
  release(): Promise<void>;
}

export interface WakeLockEnvironment {
  /** navigator.wakeLock.request, or undefined when unsupported. */
  request?: (type: "screen") => Promise<WakeLockSentinelLike>;
  /** document.visibilityState === "visible" */
  isVisible: () => boolean;
  /** Subscribe to visibilitychange; returns an unsubscribe function. */
  onVisibilityChange: (listener: () => void) => () => void;
}

export interface ScreenWakeLockHandle {
  release(): void;
}

function browserEnvironment(): WakeLockEnvironment {
  const nav = typeof navigator !== "undefined" ? navigator : undefined;
  const wakeLock = (nav as { wakeLock?: { request?: unknown } } | undefined)?.wakeLock;
  return {
    request:
      wakeLock && typeof wakeLock.request === "function"
        ? (type) =>
            (wakeLock.request as (t: "screen") => Promise<WakeLockSentinelLike>).call(
              wakeLock,
              type,
            )
        : undefined,
    isVisible: () =>
      typeof document !== "undefined" && document.visibilityState === "visible",
    onVisibilityChange: (listener) => {
      if (typeof document === "undefined") return () => undefined;
      document.addEventListener("visibilitychange", listener);
      return () => document.removeEventListener("visibilitychange", listener);
    },
  };
}

export function acquireScreenWakeLock(
  env: WakeLockEnvironment = browserEnvironment(),
): ScreenWakeLockHandle {
  let sentinel: WakeLockSentinelLike | null = null;
  let released = false;

  const acquire = () => {
    if (released || sentinel || !env.request || !env.isVisible()) return;
    env
      .request("screen")
      .then((granted) => {
        if (released) {
          void granted.release().catch(() => undefined);
          return;
        }
        sentinel = granted;
      })
      .catch(() => undefined); // denied/unsupported: run continues without it
  };

  acquire();
  const unsubscribe = env.onVisibilityChange(() => {
    if (env.isVisible()) {
      acquire();
    } else {
      // The browser auto-releases on hide; forget the stale sentinel so
      // the next visible transition re-acquires.
      sentinel = null;
    }
  });

  return {
    release() {
      released = true;
      unsubscribe();
      const held = sentinel;
      sentinel = null;
      if (held) void held.release().catch(() => undefined);
    },
  };
}
