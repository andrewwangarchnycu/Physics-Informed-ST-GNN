import type { BuildingBlock, MaterialZone, PathMetric, TreeInstance, UsageZone, Vec2 } from "./types";
import { SENSOR_RESOLUTION } from "./constants";

export function buildPredictPayload(
  site: Vec2[],
  buildings: BuildingBlock[],
  trees: TreeInstance[],
  materialZones: MaterialZone[],
  month: number,
  path: Vec2[],
  pathCanopy: { enabled: boolean; width: number },
  windOverride: { enabled: boolean; speed: number; dir: number },
  usageZones: UsageZone[]
) {
  const material_zones: Record<string, Vec2[][]> = {};
  for (const z of materialZones) {
    (material_zones[z.material] ??= []).push(z.polygon);
  }
  return {
    site_boundary: site,
    buildings: buildings.map((b) => ({
      footprint: b.footprint,
      height: b.height,
      floor_count: b.floors,
      arcade_depth: b.arcadeEnabled ? b.arcadeDepth : 0,
    })),
    trees: trees.map((t) => ({ x: t.x, y: t.y, radius: t.radius, height: t.height })),
    material_zones,
    usage_zones: usageZones.map((z) => ({ polygon: z.polygon, weight: z.weight })),
    sensor_resolution: SENSOR_RESOLUTION,
    month,
    path: pathCanopy.enabled && path.length >= 2 ? path : undefined,
    path_canopy: pathCanopy.enabled,
    path_canopy_width: pathCanopy.width,
    wind_speed_override: windOverride.enabled ? windOverride.speed : undefined,
    wind_dir_override: windOverride.enabled ? windOverride.dir : undefined,
  };
}

function siteBbox(site: Vec2[]): [number, number, number, number] {
  const xs = site.map((p) => p[0]);
  const ys = site.map((p) => p[1]);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

export function buildOptimizePayload(
  site: Vec2[],
  path: Vec2[],
  usageZones: UsageZone[],
  cfg: {
    n_buildings: number;
    n_trees: number;
    pop_size: number;
    n_gen: number;
    setback: number;
    far_max: number;
    bcr_max: number;
    use_walkway: boolean;
    path_objectives: PathMetric[];
    use_path_canopy: boolean;
    arcade_depth: number;
    tree_r_min: number;
    tree_r_max: number;
    tree_h_min: number;
    tree_h_max: number;
    freeform: boolean;
    n_shape_verts: number;
    shape_r_min: number;
    shape_r_max: number;
    tower_enabled: boolean;
    tower_scale_min: number;
    tower_scale_max: number;
    tower_extra_floor_min: number;
    tower_extra_floor_max: number;
    use_wind_override: boolean;
    wind_speed: number;
    wind_dir: number;
    path_freeform: boolean;
    n_path_verts: number;
    path_offset_min: number;
    path_offset_max: number;
    path_avoid_buildings: boolean;
  }
) {
  const useFreeformPath = cfg.use_walkway && cfg.path_freeform && path.length >= 2;
  return {
    site_boundary: site,
    setback: cfg.setback,
    far_max: cfg.far_max,
    bcr_max: cfg.bcr_max,
    pop_size: cfg.pop_size,
    n_gen: cfg.n_gen,
    floor_height: 4.5,
    walkway_route: cfg.use_walkway && path.length >= 2 ? path : undefined,
    path_objectives:
      cfg.use_walkway && path.length >= 2 && cfg.path_objectives.length > 0
        ? cfg.path_objectives
        : undefined,
    path_canopy: cfg.use_walkway && cfg.use_path_canopy && path.length >= 2,
    path_canopy_width: 3.0,
    arcade_depth: cfg.arcade_depth,
    wind_speed_override: cfg.use_wind_override ? cfg.wind_speed : undefined,
    wind_dir_override: cfg.use_wind_override ? cfg.wind_dir : undefined,
    path_avoid_buildings: useFreeformPath && cfg.path_avoid_buildings,
    usage_zones: usageZones.map((z) => ({ polygon: z.polygon, weight: z.weight })),
    chromosome_config: {
      site_bbox: siteBbox(site),
      n_buildings: cfg.n_buildings,
      n_trees: cfg.n_trees,
      floor_range: [2, 8],
      bldg_w_range: [8, 30],
      bldg_d_range: [8, 30],
      tree_r_range: [cfg.tree_r_min, cfg.tree_r_max],
      tree_h_range: [cfg.tree_h_min, cfg.tree_h_max],
      floor_height: 4.5,
      arcade_depth: cfg.arcade_depth,
      freeform: cfg.freeform,
      n_shape_verts: cfg.n_shape_verts,
      shape_r_range: [cfg.shape_r_min, cfg.shape_r_max],
      tower_enabled: cfg.tower_enabled,
      tower_scale_range: [cfg.tower_scale_min, cfg.tower_scale_max],
      tower_extra_floor_range: [cfg.tower_extra_floor_min, cfg.tower_extra_floor_max],
      path_freeform: useFreeformPath,
      path_anchors: useFreeformPath ? path : [],
      n_path_verts: cfg.n_path_verts,
      path_offset_range: [cfg.path_offset_min, cfg.path_offset_max],
      path_avoid_buildings: useFreeformPath && cfg.path_avoid_buildings,
    },
  };
}
