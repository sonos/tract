// Steady a single-frame mask. A new score is mixed toward the previous mix by how
// close it sits to one half. A sure 0 or 1 replaces the history. A score of one half
// keeps 70% of it. More trails a moving person, and less flickers inside a still one.
export const BLEND_KEEP = 0.7;

// The picture runs the mix through a smooth step, after the edge pass. It starts a
// little early, toward the person, and it is flat below 0.225 and above 0.685. A
// score that drifts across a threshold fades instead of popping.
export const CURVE_START = 0.26;
export const CURVE_END = 0.72;
export const CURVE_BIAS = 0.035;

// 1 at one half, 0 at 0 and at 1. Squared so the mix falls off before either end.
export function maskUncertainty(value) {
  const centered = Math.min(Math.abs(value - 0.5) * 2, 1);
  return 1 - centered * centered;
}

export function blendConfidence(previous, current) {
  const keep = maskUncertainty(current) * BLEND_KEEP;
  return current + (previous - current) * keep;
}

export function showMask(blended) {
  const t = (blended + CURVE_BIAS - CURVE_START) / (CURVE_END - CURVE_START);
  const x = Math.min(Math.max(t, 0), 1);
  return x * x * (3 - 2 * x);
}

// `previous` is the stored mix. Returns the mix to store and the value to draw.
export function holdMask(previous, current) {
  const blended = blendConfidence(previous, current);
  return {blended, shown: showMask(blended)};
}
