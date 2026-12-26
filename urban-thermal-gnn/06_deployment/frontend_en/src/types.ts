export type Vec2 = [number, number];

export interface BuildingBlock {
  id: string;
  footprint: Vec2[]; // >=3 points, site-local meters, CCW
  height: number; // m
  floors: number;
  arcadeEnabled: boolean;
  arcadeDepth: number; // m, ground-floor eave/awning depth outside footprint
}

export interface TreeInstance {
  id: string;
  x: number;
  y: number;
  radius: number;
  height: number;
}

export const MATERIALS = [
  "grass",
  "concrete",
  "asphalt",
  "permeable_pavement",
  "water",
  "bare_soil",
] as const;
export type MaterialName = (typeof MATERIALS)[number];

export const MATERIAL_COLORS: Record<MaterialName, string> = {
  grass: "#4caf50",
  concrete: "#9e9e9e",
  asphalt: "#37474f",
  permeable_pavement: "#c9b18c",
  water: "#2196f3",
  bare_soil: "#8d6e63",
};

export interface MaterialZone {
  id: string;
  material: MaterialName;
  polygon: Vec2[];
}

// User-drawn pedestrian usage-intensity zone. weight=1.0 is neutral
// (matches the default outside every zone); >1 = busier than average
// (plaza/entrance), <1 = quieter (unused lawn). Feeds both the predict
// summary's mean_utci_weighted and the GA's f1 objective — see
// geometry_converter.compute_usage_weights.
export interface UsageZone {
  id: string;
  weight: number;
  polygon: Vec2[];
}

export interface SimResult {
  sensor_pts: Vec2[];
  utci_all: number[][]; // (N, T)
  utci_class: number[];
  hours: number[];
  month: number;
  summary: { mean_utci: number; mean_utci_weighted: number; max_utci: number; min_utci: number };
}

// Path-thermal-comfort metrics available as independent Pareto objectives
// (07_optimization/fitness.py PATH_METRICS) — a user picks any subset in
// GAPanel, each becomes its own f_i alongside mean_utci/green_ratio rather
// than one pre-weighted scalar, so the GA returns a genuine tradeoff front.
export const PATH_METRICS = ["phi_penalty", "peak_utci", "mean_utci_path", "exceedance_ratio"] as const;
export type PathMetric = (typeof PATH_METRICS)[number];
export const PATH_METRIC_LABELS: Record<PathMetric, string> = {
  phi_penalty: "Heat exposure intensity (phi)",
  peak_utci: "Path peak UTCI",
  mean_utci_path: "Path mean UTCI",
  exceedance_ratio: "Share above 26°C",
};

export interface ParetoDesign {
  genes: number[];
  design: {
    buildings: {
      cx: number; cy: number; w: number; d: number; rot: number; floors: number;
      radii?: number[]; // present when the GA ran in free-form mode
    }[];
    trees: { x: number; y: number; radius: number; height: number }[];
    path?: Vec2[]; // present when the GA ran in path free-form mode
  };
  mean_utci: number;
  green_ratio: number;
  walkway_exposure?: number; // back-compat alias for phi_penalty
  phi_penalty?: number;
  peak_utci?: number;
  mean_utci_path?: number;
  exceedance_ratio?: number;
  far: number;
  bcr: number;
  violation: number;
}

export interface GAProgress {
  generation: number;
  n_gen: number;
  n_feasible: number;
  best_utci: number;
  best_green: number;
  best_walkway_exposure?: number; // back-compat alias for best_phi_penalty
  best_phi_penalty?: number;
  best_peak_utci?: number;
  best_mean_utci_path?: number;
  best_exceedance_ratio?: number;
  elapsed_s: number;
  pareto_count: number;
  pareto_front: number[][];
}

// generic drag target dispatched by the ground plane / handles
export type DragTarget =
  | { kind: "building_vertex"; id: string; index: number }
  | { kind: "building_move"; id: string }
  | { kind: "tree"; id: string }
  | { kind: "zone_vertex"; id: string; index: number }
  | { kind: "zone_move"; id: string }
  | { kind: "usage_zone_vertex"; id: string; index: number }
  | { kind: "usage_zone_move"; id: string }
  | { kind: "path_vertex"; index: number }
  | { kind: "site_vertex"; index: number }
  | null;
