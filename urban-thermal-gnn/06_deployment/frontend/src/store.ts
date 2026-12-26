import { create } from "zustand";
import type {
  BuildingBlock,
  DragTarget,
  GAProgress,
  MaterialName,
  MaterialZone,
  ParetoDesign,
  PathMetric,
  SimResult,
  TreeInstance,
  UsageZone,
  Vec2,
} from "./types";
import { roadSegmentToPolygon, starFootprint } from "./geom";
import type { OsmImportResult, Rhino3dmImportResult } from "./fileIO";

let _uid = 0;
export const uid = (prefix: string) => `${prefix}_${++_uid}_${Date.now().toString(36)}`;

function rectFootprint(cx: number, cy: number, w: number, d: number): Vec2[] {
  const hw = w / 2,
    hd = d / 2;
  return [
    [cx - hw, cy - hd],
    [cx + hw, cy - hd],
    [cx + hw, cy + hd],
    [cx - hw, cy + hd],
  ];
}

interface SceneState {
  site: Vec2[];
  buildings: BuildingBlock[];
  trees: TreeInstance[];
  materialZones: MaterialZone[];
  usageZones: UsageZone[];
  path: Vec2[];
  selectedBuildingId: string | null;

  // ground reference grid — toggle-off avoids z-fighting flicker against
  // the ground plane/material zones at long view distances or shallow
  // camera angles (coplanar-ish surfaces + far=3000 camera reduces depth
  // buffer precision).
  showGrid: boolean;
  setShowGrid: (v: boolean) => void;

  // Bumped to trigger a camera reset to a north-up bird's-eye view (see
  // CameraController in SceneCanvas.tsx) — lets a user directly compare
  // the scene against a real map (Google Maps etc, always drawn north-up)
  // without ambiguity from free OrbitControls rotation, which otherwise
  // makes east/west swap sides on screen depending on viewing angle (not
  // a data bug — see the OSM import investigation this addresses).
  cameraResetToken: number;
  resetCameraNorthUp: () => void;

  drag: DragTarget;
  setDrag: (d: DragTarget) => void;
  dragMoveTo: (x: number, y: number) => void;

  addSiteVertex: () => void;
  moveSiteVertex: (index: number, x: number, y: number) => void;
  removeSiteVertex: (index: number) => void;

  addBuilding: () => void;
  removeBuilding: (id: string) => void;
  selectBuilding: (id: string | null) => void;
  moveBuildingVertex: (id: string, index: number, x: number, y: number) => void;
  addBuildingVertex: (id: string) => void;
  removeBuildingVertex: (id: string, index: number) => void;
  setBuildingHeight: (id: string, height: number) => void;
  setBuildingFloors: (id: string, floors: number) => void;
  bumpBuildingHeight: (id: string, deltaM: number) => void;
  translateBuilding: (id: string, dx: number, dy: number) => void;
  setBuildingArcade: (id: string, enabled: boolean) => void;
  setBuildingArcadeDepth: (id: string, depth: number) => void;

  addTree: (x: number, y: number) => void;
  removeTree: (id: string) => void;
  moveTree: (id: string, x: number, y: number) => void;
  setTreeRadius: (id: string, r: number) => void;
  setTreeHeight: (id: string, h: number) => void;

  addMaterialZone: (material: MaterialName) => void;
  removeMaterialZone: (id: string) => void;
  setZoneMaterial: (id: string, material: MaterialName) => void;
  moveZoneVertex: (id: string, index: number, x: number, y: number) => void;
  translateZone: (id: string, dx: number, dy: number) => void;
  addZoneVertex: (id: string) => void;
  removeZoneVertex: (id: string, index: number) => void;

  addUsageZone: () => void;
  removeUsageZone: (id: string) => void;
  setUsageZoneWeight: (id: string, weight: number) => void;
  moveUsageZoneVertex: (id: string, index: number, x: number, y: number) => void;
  translateUsageZone: (id: string, dx: number, dy: number) => void;
  addUsageZoneVertex: (id: string) => void;
  removeUsageZoneVertex: (id: string, index: number) => void;

  addPathVertex: (x: number, y: number) => void;
  movePathVertex: (index: number, x: number, y: number) => void;
  removePathVertex: (index: number) => void;
  clearPath: () => void;

  pathCanopy: { enabled: boolean; width: number };
  setPathCanopyEnabled: (v: boolean) => void;
  setPathCanopyWidth: (w: number) => void;

  // "what-if" wind exploration knob (predict mode) — see shared/climate.py
  // apply_wind_override. Disabled by default: real EPW/CWB typical-day wind.
  windOverride: { enabled: boolean; speed: number; dir: number };
  setWindOverrideEnabled: (v: boolean) => void;
  setWindOverrideSpeed: (v: number) => void;
  setWindOverrideDir: (v: number) => void;

  applyParetoDesign: (d: ParetoDesign, floorHeight: number) => void;
  importRhino3dm: (r: Rhino3dmImportResult) => void;
  importOsmResult: (r: OsmImportResult) => void;

  // ── simulation ──
  sim: {
    running: boolean;
    result: SimResult | null;
    hourIdx: number;
    month: number;
    error: string | null;
    colorMode: "auto" | "absolute";
    heatmapStyle: "field" | "points";
  };
  setSimRunning: (v: boolean) => void;
  setSimResult: (r: SimResult) => void;
  setSimError: (e: string | null) => void;
  setHourIdx: (i: number) => void;
  setMonth: (m: number) => void;
  setColorMode: (m: "auto" | "absolute") => void;
  setHeatmapStyle: (s: "field" | "points") => void;

  // ── NSGA-II ──
  ga: {
    running: boolean;
    jobId: string | null;
    log: GAProgress[];
    pareto: ParetoDesign[];
    error: string | null;
    config: {
      n_buildings: number;
      n_trees: number;
      pop_size: number;
      n_gen: number;
      setback: number;
      far_max: number;
      bcr_max: number;
      use_walkway: boolean;
      path_objectives: PathMetric[]; // active subset of PATH_METRICS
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
    };
  };
  setGaRunning: (v: boolean, jobId?: string | null) => void;
  pushGaProgress: (p: GAProgress) => void;
  setGaPareto: (p: ParetoDesign[]) => void;
  setGaError: (e: string | null) => void;
  setGaConfig: (c: Partial<SceneState["ga"]["config"]>) => void;
  resetGaLog: () => void;
}

export const useScene = create<SceneState>((set, get) => ({
  site: [
    [0, 0],
    [80, 0],
    [80, 80],
    [0, 80],
  ],
  buildings: [
    {
      id: uid("b"), footprint: rectFootprint(25, 25, 18, 14), height: 27, floors: 6,
      arcadeEnabled: false, arcadeDepth: 3,
    },
  ],
  trees: [
    { id: uid("t"), x: 60, y: 20, radius: 3, height: 6 },
    { id: uid("t"), x: 60, y: 55, radius: 2.5, height: 5 },
  ],
  materialZones: [],
  usageZones: [],
  path: [
    [5, 40],
    [75, 40],
  ],
  selectedBuildingId: null,

  showGrid: true,
  setShowGrid: (v) => set({ showGrid: v }),

  cameraResetToken: 0,
  resetCameraNorthUp: () => set((s) => ({ cameraResetToken: s.cameraResetToken + 1 })),

  drag: null,
  setDrag: (d) => set({ drag: d }),
  dragMoveTo: (x, y) => {
    const d = get().drag;
    if (!d) return;
    if (d.kind === "building_vertex") get().moveBuildingVertex(d.id, d.index, x, y);
    else if (d.kind === "building_move") {
      const b = get().buildings.find((bb) => bb.id === d.id);
      if (b) {
        const cx = b.footprint.reduce((s, p) => s + p[0], 0) / b.footprint.length;
        const cy = b.footprint.reduce((s, p) => s + p[1], 0) / b.footprint.length;
        get().translateBuilding(d.id, x - cx, y - cy);
      }
    } else if (d.kind === "tree") get().moveTree(d.id, x, y);
    else if (d.kind === "zone_vertex") get().moveZoneVertex(d.id, d.index, x, y);
    else if (d.kind === "zone_move") {
      const z = get().materialZones.find((zz) => zz.id === d.id);
      if (z) {
        const cx = z.polygon.reduce((s, p) => s + p[0], 0) / z.polygon.length;
        const cy = z.polygon.reduce((s, p) => s + p[1], 0) / z.polygon.length;
        get().translateZone(d.id, x - cx, y - cy);
      }
    } else if (d.kind === "usage_zone_vertex") get().moveUsageZoneVertex(d.id, d.index, x, y);
    else if (d.kind === "usage_zone_move") {
      const z = get().usageZones.find((zz) => zz.id === d.id);
      if (z) {
        const cx = z.polygon.reduce((s, p) => s + p[0], 0) / z.polygon.length;
        const cy = z.polygon.reduce((s, p) => s + p[1], 0) / z.polygon.length;
        get().translateUsageZone(d.id, x - cx, y - cy);
      }
    } else if (d.kind === "path_vertex") get().movePathVertex(d.index, x, y);
    else if (d.kind === "site_vertex") get().moveSiteVertex(d.index, x, y);
  },

  addSiteVertex: () =>
    set((s) => {
      const fp = s.site;
      const n = fp.length;
      let bestI = 0,
        bestLen = -1;
      for (let i = 0; i < n; i++) {
        const a = fp[i],
          c = fp[(i + 1) % n];
        const len = Math.hypot(c[0] - a[0], c[1] - a[1]);
        if (len > bestLen) {
          bestLen = len;
          bestI = i;
        }
      }
      const a = fp[bestI],
        c = fp[(bestI + 1) % n];
      const mid: Vec2 = [(a[0] + c[0]) / 2, (a[1] + c[1]) / 2];
      return { site: [...fp.slice(0, bestI + 1), mid, ...fp.slice(bestI + 1)] };
    }),
  moveSiteVertex: (index, x, y) =>
    set((s) => ({ site: s.site.map((p, i) => (i === index ? [x, y] : p)) })),
  removeSiteVertex: (index) =>
    set((s) => (s.site.length <= 3 ? s : { site: s.site.filter((_, i) => i !== index) })),

  addBuilding: () =>
    set((s) => {
      const cx = 10 + Math.random() * 60;
      const cy = 10 + Math.random() * 60;
      return {
        buildings: [
          ...s.buildings,
          {
            id: uid("b"), footprint: rectFootprint(cx, cy, 12, 10), height: 18, floors: 4,
            arcadeEnabled: false, arcadeDepth: 3,
          },
        ],
      };
    }),
  removeBuilding: (id) =>
    set((s) => ({
      buildings: s.buildings.filter((b) => b.id !== id),
      selectedBuildingId: s.selectedBuildingId === id ? null : s.selectedBuildingId,
    })),
  selectBuilding: (id) => set({ selectedBuildingId: id }),
  moveBuildingVertex: (id, index, x, y) =>
    set((s) => ({
      buildings: s.buildings.map((b) =>
        b.id === id ? { ...b, footprint: b.footprint.map((p, i) => (i === index ? [x, y] : p)) } : b
      ),
    })),
  addBuildingVertex: (id) =>
    set((s) => ({
      buildings: s.buildings.map((b) => {
        if (b.id !== id) return b;
        const fp = b.footprint;
        const n = fp.length;
        // insert midpoint between the longest edge's endpoints
        let bestI = 0,
          bestLen = -1;
        for (let i = 0; i < n; i++) {
          const a = fp[i],
            c = fp[(i + 1) % n];
          const len = Math.hypot(c[0] - a[0], c[1] - a[1]);
          if (len > bestLen) {
            bestLen = len;
            bestI = i;
          }
        }
        const a = fp[bestI],
          c = fp[(bestI + 1) % n];
        const mid: Vec2 = [(a[0] + c[0]) / 2, (a[1] + c[1]) / 2];
        const next = [...fp.slice(0, bestI + 1), mid, ...fp.slice(bestI + 1)];
        return { ...b, footprint: next };
      }),
    })),
  removeBuildingVertex: (id, index) =>
    set((s) => ({
      buildings: s.buildings.map((b) =>
        b.id === id && b.footprint.length > 3
          ? { ...b, footprint: b.footprint.filter((_, i) => i !== index) }
          : b
      ),
    })),
  setBuildingHeight: (id, height) =>
    set((s) => ({
      buildings: s.buildings.map((b) =>
        b.id === id ? { ...b, height: Math.max(3, height), floors: Math.max(1, Math.round(Math.max(3, height) / 4.5)) } : b
      ),
    })),
  bumpBuildingHeight: (id, deltaM) => {
    const b = get().buildings.find((x) => x.id === id);
    if (!b) return;
    get().setBuildingHeight(id, b.height + deltaM);
  },
  setBuildingFloors: (id, floors) =>
    set((s) => ({
      buildings: s.buildings.map((b) =>
        b.id === id ? { ...b, floors: Math.max(1, floors), height: Math.max(1, floors) * 4.5 } : b
      ),
    })),
  translateBuilding: (id, dx, dy) =>
    set((s) => ({
      buildings: s.buildings.map((b) =>
        b.id === id
          ? { ...b, footprint: b.footprint.map(([x, y]) => [x + dx, y + dy] as Vec2) }
          : b
      ),
    })),
  setBuildingArcade: (id, enabled) =>
    set((s) => ({ buildings: s.buildings.map((b) => (b.id === id ? { ...b, arcadeEnabled: enabled } : b)) })),
  setBuildingArcadeDepth: (id, depth) =>
    set((s) => ({
      buildings: s.buildings.map((b) => (b.id === id ? { ...b, arcadeDepth: Math.max(0.5, depth) } : b)),
    })),
  addTree: (x, y) =>
    set((s) => ({ trees: [...s.trees, { id: uid("t"), x, y, radius: 3, height: 6 }] })),
  removeTree: (id) => set((s) => ({ trees: s.trees.filter((t) => t.id !== id) })),
  moveTree: (id, x, y) =>
    set((s) => ({ trees: s.trees.map((t) => (t.id === id ? { ...t, x, y } : t)) })),
  setTreeRadius: (id, r) =>
    set((s) => ({ trees: s.trees.map((t) => (t.id === id ? { ...t, radius: Math.max(0.5, r) } : t)) })),
  setTreeHeight: (id, h) =>
    set((s) => ({ trees: s.trees.map((t) => (t.id === id ? { ...t, height: Math.max(1, h) } : t)) })),

  addMaterialZone: (material) =>
    set((s) => ({
      materialZones: [
        ...s.materialZones,
        { id: uid("z"), material, polygon: rectFootprint(40, 40, 16, 16) },
      ],
    })),
  removeMaterialZone: (id) => set((s) => ({ materialZones: s.materialZones.filter((z) => z.id !== id) })),
  setZoneMaterial: (id, material) =>
    set((s) => ({ materialZones: s.materialZones.map((z) => (z.id === id ? { ...z, material } : z)) })),
  moveZoneVertex: (id, index, x, y) =>
    set((s) => ({
      materialZones: s.materialZones.map((z) =>
        z.id === id ? { ...z, polygon: z.polygon.map((p, i) => (i === index ? [x, y] : p)) } : z
      ),
    })),
  translateZone: (id, dx, dy) =>
    set((s) => ({
      materialZones: s.materialZones.map((z) =>
        z.id === id ? { ...z, polygon: z.polygon.map(([x, y]) => [x + dx, y + dy] as Vec2) } : z
      ),
    })),
  addZoneVertex: (id) =>
    set((s) => ({
      materialZones: s.materialZones.map((z) => {
        if (z.id !== id) return z;
        const fp = z.polygon;
        const n = fp.length;
        let bestI = 0,
          bestLen = -1;
        for (let i = 0; i < n; i++) {
          const a = fp[i],
            c = fp[(i + 1) % n];
          const len = Math.hypot(c[0] - a[0], c[1] - a[1]);
          if (len > bestLen) {
            bestLen = len;
            bestI = i;
          }
        }
        const a = fp[bestI],
          c = fp[(bestI + 1) % n];
        const mid: Vec2 = [(a[0] + c[0]) / 2, (a[1] + c[1]) / 2];
        return { ...z, polygon: [...fp.slice(0, bestI + 1), mid, ...fp.slice(bestI + 1)] };
      }),
    })),
  removeZoneVertex: (id, index) =>
    set((s) => ({
      materialZones: s.materialZones.map((z) =>
        z.id === id && z.polygon.length > 3 ? { ...z, polygon: z.polygon.filter((_, i) => i !== index) } : z
      ),
    })),

  addUsageZone: () =>
    set((s) => ({
      usageZones: [...s.usageZones, { id: uid("u"), weight: 1.5, polygon: rectFootprint(40, 40, 16, 16) }],
    })),
  removeUsageZone: (id) => set((s) => ({ usageZones: s.usageZones.filter((z) => z.id !== id) })),
  setUsageZoneWeight: (id, weight) =>
    set((s) => ({
      usageZones: s.usageZones.map((z) => (z.id === id ? { ...z, weight: Math.max(0, weight) } : z)),
    })),
  moveUsageZoneVertex: (id, index, x, y) =>
    set((s) => ({
      usageZones: s.usageZones.map((z) =>
        z.id === id ? { ...z, polygon: z.polygon.map((p, i) => (i === index ? [x, y] : p)) } : z
      ),
    })),
  translateUsageZone: (id, dx, dy) =>
    set((s) => ({
      usageZones: s.usageZones.map((z) =>
        z.id === id ? { ...z, polygon: z.polygon.map(([x, y]) => [x + dx, y + dy] as Vec2) } : z
      ),
    })),
  addUsageZoneVertex: (id) =>
    set((s) => ({
      usageZones: s.usageZones.map((z) => {
        if (z.id !== id) return z;
        const fp = z.polygon;
        const n = fp.length;
        let bestI = 0,
          bestLen = -1;
        for (let i = 0; i < n; i++) {
          const a = fp[i],
            c = fp[(i + 1) % n];
          const len = Math.hypot(c[0] - a[0], c[1] - a[1]);
          if (len > bestLen) {
            bestLen = len;
            bestI = i;
          }
        }
        const a = fp[bestI],
          c = fp[(bestI + 1) % n];
        const mid: Vec2 = [(a[0] + c[0]) / 2, (a[1] + c[1]) / 2];
        return { ...z, polygon: [...fp.slice(0, bestI + 1), mid, ...fp.slice(bestI + 1)] };
      }),
    })),
  removeUsageZoneVertex: (id, index) =>
    set((s) => ({
      usageZones: s.usageZones.map((z) =>
        z.id === id && z.polygon.length > 3 ? { ...z, polygon: z.polygon.filter((_, i) => i !== index) } : z
      ),
    })),

  addPathVertex: (x, y) => set((s) => ({ path: [...s.path, [x, y]] })),
  movePathVertex: (index, x, y) =>
    set((s) => ({ path: s.path.map((p, i) => (i === index ? [x, y] : p)) })),
  removePathVertex: (index) =>
    set((s) => (s.path.length <= 2 ? s : { path: s.path.filter((_, i) => i !== index) })),
  clearPath: () => set({ path: [] }),

  pathCanopy: { enabled: false, width: 3 },
  setPathCanopyEnabled: (v) => set((s) => ({ pathCanopy: { ...s.pathCanopy, enabled: v } })),
  setPathCanopyWidth: (w) => set((s) => ({ pathCanopy: { ...s.pathCanopy, width: Math.max(0.5, w) } })),

  windOverride: { enabled: false, speed: 2.5, dir: 220 },
  setWindOverrideEnabled: (v) => set((s) => ({ windOverride: { ...s.windOverride, enabled: v } })),
  setWindOverrideSpeed: (v) =>
    set((s) => ({ windOverride: { ...s.windOverride, speed: Math.max(0, Math.min(8, v)) } })),
  setWindOverrideDir: (v) =>
    set((s) => ({ windOverride: { ...s.windOverride, dir: ((v % 360) + 360) % 360 } })),

  applyParetoDesign: (d, floorHeight) =>
    set((s) => ({
      buildings: d.design.buildings.map((b) => ({
        id: uid("b"),
        footprint: b.radii ? starFootprint(b.cx, b.cy, b.radii) : rectFootprint(b.cx, b.cy, b.w, b.d),
        height: b.floors * floorHeight,
        floors: b.floors,
        arcadeEnabled: s.ga.config.arcade_depth > 0,
        arcadeDepth: s.ga.config.arcade_depth > 0 ? s.ga.config.arcade_depth : 3,
      })),
      trees: d.design.trees.map((t) => ({ id: uid("t"), x: t.x, y: t.y, radius: t.radius, height: t.height })),
      ...(d.design.path ? { path: d.design.path } : {}),
    })),

  // .3dm import (rhino3dm_io.py) — adds buildings/trees to the existing
  // scene (non-destructive, unlike applyParetoDesign's replace) and
  // replaces the site boundary only when the file actually had one, since
  // most CAD exports won't carry a dedicated "site" curve.
  importRhino3dm: (r) =>
    set((s) => ({
      ...(r.site_boundary && r.site_boundary.length >= 3 ? { site: r.site_boundary } : {}),
      buildings: [
        ...s.buildings,
        ...r.buildings.map((b) => ({
          id: uid("b"),
          footprint: b.footprint,
          height: b.height,
          floors: b.floor_count,
          arcadeEnabled: false,
          arcadeDepth: 3,
        })),
      ],
      trees: [
        ...s.trees,
        ...r.trees.map((t) => ({ id: uid("t"), x: t.x, y: t.y, radius: t.radius, height: t.height })),
      ],
    })),

  // OSM import (sensing_integration/osm_loader.py via /api/osm_import) —
  // real building footprints become BuildingBlocks, landuse polygons
  // become material zones, and road centerlines are buffered by their
  // OSM-tag width into thin asphalt zones (the scene editor has no
  // separate "road" primitive). All added, nothing replaced — OSM has no
  // notion of "site boundary" so that's left for the user to draw/keep.
  importOsmResult: (r) =>
    set((s) => {
      const newZones = [
        ...Object.entries(r.material_zones).flatMap(([material, polys]) =>
          polys.map((polygon) => ({ id: uid("z"), material: material as MaterialName, polygon: polygon as Vec2[] }))
        ),
        ...r.roads.flatMap((road) =>
          road.coords.slice(0, -1).map((p0, i) => ({
            id: uid("z"),
            material: "asphalt" as MaterialName,
            polygon: roadSegmentToPolygon(p0, road.coords[i + 1], road.width_m),
          }))
        ),
      ];
      return {
        buildings: [
          ...s.buildings,
          ...r.buildings.map((b) => ({
            id: uid("b"),
            footprint: b.footprint,
            height: b.height,
            floors: b.floor_count,
            arcadeEnabled: false,
            arcadeDepth: 3,
          })),
        ],
        materialZones: [...s.materialZones, ...newZones],
      };
    }),

  sim: { running: false, result: null, hourIdx: 4, month: 7, error: null, colorMode: "auto", heatmapStyle: "field" },
  setSimRunning: (v) => set((s) => ({ sim: { ...s.sim, running: v } })),
  setSimResult: (r) =>
    set((s) => ({ sim: { ...s.sim, result: r, running: false, error: null, hourIdx: Math.min(s.sim.hourIdx, r.hours.length - 1) } })),
  setSimError: (e) => set((s) => ({ sim: { ...s.sim, error: e, running: false } })),
  setHourIdx: (i) => set((s) => ({ sim: { ...s.sim, hourIdx: i } })),
  setMonth: (m) => set((s) => ({ sim: { ...s.sim, month: m } })),
  setColorMode: (m) => set((s) => ({ sim: { ...s.sim, colorMode: m } })),
  setHeatmapStyle: (st) => set((s) => ({ sim: { ...s.sim, heatmapStyle: st } })),

  ga: {
    running: false,
    jobId: null,
    log: [],
    pareto: [],
    error: null,
    config: {
      n_buildings: 3,
      n_trees: 6,
      pop_size: 30,
      n_gen: 30,
      setback: 3,
      far_max: 3,
      bcr_max: 0.6,
      use_walkway: true,
      path_objectives: ["phi_penalty"],
      use_path_canopy: false,
      arcade_depth: 0,
      tree_r_min: 1.5,
      tree_r_max: 5,
      tree_h_min: 3,
      tree_h_max: 10,
      freeform: false,
      n_shape_verts: 8,
      shape_r_min: 3,
      shape_r_max: 15,
      tower_enabled: false,
      tower_scale_min: 0.35,
      tower_scale_max: 0.7,
      tower_extra_floor_min: 2,
      tower_extra_floor_max: 10,
      use_wind_override: false,
      wind_speed: 2.5,
      wind_dir: 220,
      path_freeform: false,
      n_path_verts: 3,
      path_offset_min: -8,
      path_offset_max: 8,
      path_avoid_buildings: false,
    },
  },
  setGaRunning: (v, jobId = null) => set((s) => ({ ga: { ...s.ga, running: v, jobId: v ? jobId : s.ga.jobId } })),
  pushGaProgress: (p) => set((s) => ({ ga: { ...s.ga, log: [...s.ga.log, p] } })),
  setGaPareto: (p) => set((s) => ({ ga: { ...s.ga, pareto: p } })),
  setGaError: (e) => set((s) => ({ ga: { ...s.ga, error: e, running: false } })),
  setGaConfig: (c) => set((s) => ({ ga: { ...s.ga, config: { ...s.ga.config, ...c } } })),
  resetGaLog: () => set((s) => ({ ga: { ...s.ga, log: [], pareto: [] } })),
}));
