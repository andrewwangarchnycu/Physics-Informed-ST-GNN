// Must match 06_deployment/geometry_converter.py generate_sensor_grid's
// default resolution AND payload.ts's sensor_resolution — the frontend
// reconstructs the backend's regular sensor grid (see HeatmapField.tsx),
// so this value has to stay in lockstep with what's actually sent/used.
export const SENSOR_RESOLUTION = 2.0;

// Mirrors shared/climate.py WIND_SPEED_MIN/MAX — 0-8 m/s matches both the
// real CWB Jun/Jul/Aug climatology at this site (raw obs 0-7.9 m/s, p99=6.2)
// and the model's own wind_speed/8.0 normalisation constant
// (04_training/train.py build_env_time_seq), so it's not an arbitrary UI
// choice — it's the range the architecture itself was normalised against.
export const WIND_SPEED_MIN = 0;
export const WIND_SPEED_MAX = 8;

const COMPASS_DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
export function compassLabel(deg: number): string {
  return COMPASS_DIRS[Math.round(((deg % 360) + 360) % 360 / 45) % 8];
}
