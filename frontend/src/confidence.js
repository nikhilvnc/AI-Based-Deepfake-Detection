// Presentation bands for uncalibrated model support.
export function confidenceLevel(value) {
  if (!Number.isFinite(value) || value < 0 || value > 1) return null;
  if (value < 0.7) return {label: 'Low', level: 1};
  if (value < 0.9) return {label: 'Medium', level: 2};
  return {label: 'High', level: 3};
}
