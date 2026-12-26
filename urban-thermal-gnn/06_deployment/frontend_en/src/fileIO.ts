import type { BuildingBlock, TreeInstance, Vec2 } from "./types";

export interface Rhino3dmImportResult {
  site_boundary: Vec2[] | null;
  buildings: { footprint: Vec2[]; height: number; floor_count: number }[];
  trees: { x: number; y: number; radius: number; height: number }[];
  warnings: string[];
}

export async function exportScene3dm(
  site: Vec2[],
  buildings: BuildingBlock[],
  trees: TreeInstance[]
): Promise<void> {
  const res = await fetch("/api/export_3dm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      site_boundary: site,
      buildings: buildings.map((b) => ({ footprint: b.footprint, height: b.height, floor_count: b.floors })),
      trees: trees.map((t) => ({ x: t.x, y: t.y, radius: t.radius, height: t.height })),
    }),
  });
  if (!res.ok) throw new Error(`Export failed (HTTP ${res.status})`);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "scene.3dm";
  a.click();
  URL.revokeObjectURL(url);
}

export async function importScene3dm(file: File): Promise<Rhino3dmImportResult> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/import_3dm", { method: "POST", body: form });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail ?? `Import failed (HTTP ${res.status})`);
  }
  return res.json();
}

export interface OsmImportResult {
  buildings: { footprint: Vec2[]; height: number; floor_count: number }[];
  material_zones: Record<string, Vec2[][]>;
  roads: { coords: Vec2[]; highway: string; width_m: number; name: string }[];
  n_buildings: number;
  n_material_zones: number;
  n_roads: number;
}

export interface ClearCudaCacheResult {
  device: string;
  cleared: boolean;
  reserved_before_mb?: number;
  reserved_after_mb?: number;
  freed_mb?: number;
}

export async function clearCudaCache(): Promise<ClearCudaCacheResult> {
  const res = await fetch("/api/clear_cuda_cache", { method: "POST" });
  if (!res.ok) throw new Error(`Cache clear failed (HTTP ${res.status})`);
  return res.json();
}

export async function importOsm(lat: number, lon: number, radiusM: number): Promise<OsmImportResult> {
  const res = await fetch("/api/osm_import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lat, lon, radius_m: radiusM }),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail ?? `OSM import failed (HTTP ${res.status})`);
  }
  return res.json();
}
