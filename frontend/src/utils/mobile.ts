/**
 * Phone detection for defaulting reference-card FEM runs to the fast,
 * rough "Phone" mesh preset (2026-12-26: Quick on Tom's phone never
 * finished before the screen went off and the browser closed).
 *
 * Deliberately conservative: a coarse primary pointer on a
 * phone/tablet-width viewport, or a very narrow viewport outright.
 * A desktop with a touchscreen (fine primary pointer, wide window)
 * stays on Quick; a narrow desktop window gets Phone, which is also
 * the right default there — the user can always switch the preset.
 */
export interface PhoneLikeSignals {
  /** matchMedia("(pointer: coarse)").matches */
  coarsePointer: boolean;
  /** window.innerWidth (CSS px) */
  viewportWidth: number;
}

export function isPhoneLike(signals: PhoneLikeSignals): boolean {
  if (signals.viewportWidth <= 480) return true;
  return signals.coarsePointer && signals.viewportWidth <= 820;
}

/** Live signals from the browser; safe (desktop answer) outside one. */
export function detectPhoneLike(): boolean {
  if (typeof window === "undefined") return false;
  return isPhoneLike({
    coarsePointer:
      typeof window.matchMedia === "function" &&
      window.matchMedia("(pointer: coarse)").matches,
    viewportWidth: window.innerWidth,
  });
}
