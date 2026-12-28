"""Real-site scenes in Hsinchu City / County from the NLSC 3D building model (measured heights).

V5 took its buildings from OpenStreetMap: most heights were a default value (10.8 m) and only about a third
of the sites lie in Hsinchu. These scenes replace the V5 scenes in the training and validation sets.

  buildings : NLSC parts; touching parts of similar height are merged into one building
  trees     : ETH 10 m canopy height, same rule as V5
  sites     : 80 x 80 m, flat ground, >= 250 m from each other and from every V5 site, spread over height classes
  weather   : measured station temperature / humidity, varied wind (see script 18)

python 20_build_nlsc_scenarios.py        writes outputs/real_simulations_v6/scenarios_nlsc.pkl (ids 2000-2299)
python 18_run_design_scenarios_v6.py --set nlsc --workers 8
"""
import json, math, pickle, sys
from pathlib import Path
import numpy as np
from shapely import STRtree, make_valid, transform
from shapely.geometry import LineString, Point, box, shape
from shapely.ops import split, unary_union
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "sensing_integration")]
from canopy_loader import CanopyHeightLoader
SRC = ROOT / "data/nlsc_3D"; OUT = ROOT / "01_data_generation/outputs/real_simulations_v6/scenarios_nlsc.pkl"
TIF = ROOT / "data/canopy/ETH_GlobalCanopyHeight_10m_2020_N24E120_Map.tif"
FIRST_ID = 2000; N_SITES = 300; HALF = 40.0; CONTEXT = 90.0; MAX_B = 45; MAX_T = 40; APART = 250.0
CLASSES = ((0, 12, .35), (12, 25, .40), (25, 999, .25))          # tallest building on site (m), share of the scenes
KY = 111320.0; kx = lambda lat: KY * math.cos(math.radians(lat))


def polygons(g):
    g = make_valid(g); return [p for p in (g.geoms if hasattr(g, "geoms") else [g]) if p.geom_type == "Polygon" and p.area > 0]


def no_holes(p):
    """The room model has no courtyards: fill small holes, cut the building through large ones."""
    big = [r for r in p.interiors if box(*r.bounds).area > 60]
    p = type(p)(p.exterior, big)
    if not big: return [p]
    c = big[0].centroid; x0, y0, x1, y1 = p.bounds
    return [q for part in split(p, LineString([(c.x, y0 - 1), (c.x, y1 + 1)])).geoms for q in no_holes(part)]


def merge(parts):
    """[(polygon, height, floors)] -> buildings; touching parts within 1.5 m of height become one."""
    G = [p for p, _, _ in parts]; H = np.array([h for _, h, _ in parts]); F = np.array([f for _, _, f in parts]); A = np.array([g.area for g in G])
    label = -np.ones(len(G), int); tree = STRtree(G); groups = []
    for s in np.argsort(-A):                                        # grow from the largest part; compare with that part, so no drift
        if label[s] >= 0: continue
        label[s] = len(groups); todo = [s]; member = [s]
        while todo:
            for j in tree.query(G[todo.pop()].buffer(.2), predicate="intersects"):
                if label[j] < 0 and abs(H[j] - H[s]) <= 1.5: label[j] = label[s]; todo.append(j); member.append(j)
        groups.append(member)
    M = [(unary_union([G[i] for i in m]).buffer(.2, join_style="mitre").buffer(-.2, join_style="mitre"), float(np.average(H[m], weights=A[m])), int(round(np.average(F[m], weights=A[m])))) for m in groups]
    done, B = [], []
    for g, h, f in sorted(M, key=lambda m: -m[1]):                  # tall buildings keep overlapping ground
        g = g.simplify(.4)
        near = [q for q in done if q.intersects(g)]
        if near: g = g.difference(unary_union(near))
        for p in polygons(g):
            for q in no_holes(p):
                q = q.simplify(.1)
                if q.is_valid and q.area >= 10 and q.buffer(-.4).area > 0:
                    done.append(q); c = q.centroid
                    B.append(dict(footprint=q, height=max(h, 3.0), floors=max(f, 1), centroid=(c.x, c.y), gfa=q.area * max(f, 1), coverage=q.area,
                                  shape_type="L" if len(q.exterior.coords) > 5 else "rect"))
    return B


def build(lat, lon, G, H, F, Z, tree, open_all=False):
    k = kx(lat); d = HALF + CONTEXT; idx = tree.query(box(lon - d / k, lat - d / KY, lon + d / k, lat + d / KY)); site = box(-HALF, -HALF, HALF, HALF)
    if len(idx) < 5: return None
    P = [(p, H[i], F[i], Z[i]) for i in idx for p in polygons(transform(G[i], lambda a: (a - [lon, lat]) * [k, KY]))]
    zs = [z for p, _, _, z in P if p.intersects(site)]
    if len(zs) < 3 or np.percentile(zs, 95) - np.percentile(zs, 5) > 5: return None            # the simulation has flat ground
    B = merge([p[:3] for p in P if p[0].distance(site) <= CONTEXT])
    dist = np.array([b["footprint"].distance(site) for b in B]); on = [b for b, x in zip(B, dist) if x == 0]
    if len(on) < 2 or len(on) > MAX_B - 5: return None
    rest = sorted([(x, b) for b, x in zip(B, dist) if x > 0], key=lambda q: -q[1]["height"] / (q[0] + 5))[:MAX_B - len(on)]   # those that rise highest above the site
    solid = unary_union([b["footprint"] for b in on]); cover = solid.intersection(site).area / site.area
    if not .08 <= cover <= .65: return None
    return dict(site_polygon=site, buildings=on + [b for _, b in rest], trees=[], site_lat=lat, site_lon=lon, kind="nlsc", n_on_site=len(on), top=max(b["height"] for b in on), bcr_actual=cover,
                far_actual=sum(b["footprint"].intersection(site).area * b["floors"] for b in on) / site.area, source="nlsc_3d")


def add_trees(sc):
    c = CanopyHeightLoader(tif_path=str(TIF), site_lat=sc["site_lat"], site_lon=sc["site_lon"]); solid = unary_union([b["footprint"] for b in sc["buildings"]]); T = []
    for x in np.arange(-80, 81, 10.):
        for y in np.arange(-80, 81, 10.):
            if math.hypot(x, y) > 80 or solid.distance(Point(x, y)) < .5: continue
            h = float(c.sample_at_local(x, y))
            if h >= 3: T.append(dict(pos=(x, y), height=h, radius=.4 * h, source="eth_canopy"))
    c.close(); sc["trees"] = sorted(T, key=lambda t: math.hypot(*t["pos"]))[:MAX_T]


def main():
    G, H, F, Z, D = [], [], [], [], []
    for f in ("city", "county"):
        for x in json.loads((SRC / f"buildings_hsinchu_{f}.geojson").read_text(encoding="utf-8"))["features"]:
            p = x["properties"]; G.append(shape(x["geometry"])); H.append(p["h"]); F.append(p["floors"]); Z.append(p["z_base"]); D.append(("city/" if f == "city" else "county/") + p["district"])
    H, F, Z, D = map(np.array, (H, F, Z, D)); tree = STRtree(G); rng = np.random.default_rng(20)
    v4 = pickle.loads((ROOT / "01_data_generation/outputs/real_simulations_v4/scenarios_v4.pkl").read_bytes()); station = np.array([(s["site_lat"], s["site_lon"]) for s in v4]); sid = [s["scenario_id"] for s in v4]
    metres = lambda a, b: np.hypot((a[:, 0] - b[0]) * KY, (a[:, 1] - b[1]) * kx(b[0]))
    quota = [round(N_SITES * q) for *_, q in CLASSES]; quota[0] += N_SITES - sum(quota); S, taken = [], [tuple(q) for q in station]
    cell = np.array([(math.floor(g.bounds[1] * 1000), math.floor(g.bounds[0] * 1000)) for g in G]); _, first = np.unique(cell, axis=0, return_index=True)   # one candidate per ~100 m cell, so dense areas do not dominate
    tall = np.zeros(len(first)); inv = np.unique(cell, axis=0, return_inverse=True)[1].ravel(); np.maximum.at(tall, inv, H)
    for c, (lo, hi, _) in enumerate(CLASSES):
        pick = first[(tall >= lo) & (tall < hi)]; groups = [rng.permutation(pick[np.char.startswith(D[pick], g)]).tolist() for g in ("city", "county")]; n = [0, 0]
        while sum(n) < quota[c] and any(groups):
            g = 0 if (groups[0] and (n[0] <= n[1] or not groups[1])) else 1                        # half city, half county
            i = groups[g].pop(); p = G[i].centroid; lat, lon = p.y + rng.uniform(-25, 25) / KY, p.x + rng.uniform(-25, 25) / kx(p.y)
            if metres(np.array(taken), (lat, lon)).min() < APART: continue
            s = build(lat, lon, G, H, F, Z, tree)
            if s is None or not lo <= s["top"] < hi: continue
            s["district"] = str(D[i]); s["height_class"] = c; S.append(s); taken.append((lat, lon)); n[g] += 1
        print(f"class {lo}-{hi} m: city {n[0]}, county {n[1]} of {quota[c]}", flush=True)
    for s in S: add_trees(s)
    order = np.array([s["height_class"] for s in S]); split_ = np.empty(len(S), object)               # 70/15/15 within every height class
    for c in range(3):
        q = rng.permutation(np.flatnonzero(order == c)); a, b = round(.7 * len(q)), round(.85 * len(q)); split_[q[:a]], split_[q[a:b]], split_[q[b:]] = "train", "val", "test"
    n = len(S); month = rng.permutation(np.resize([6, 7, 8], n)); wind = .5 + 7.5 * (rng.permutation(n) + rng.random(n)) / n
    for i, s in enumerate(S):
        r = metres(station, (s["site_lat"], s["site_lon"])); j = int(r.argmin())
        s.update(scenario_id=FIRST_ID + i, split=str(split_[i]), assigned_month=int(month[i]), wind_mode=str(rng.choice(["cwb", "scaled", "constant"], p=[.40, .35, .25])),
                 wind_mean=float(wind[i]), wind_from=float(rng.uniform(0, 360)), station=int(sid[j]) if r[j] < 3000 else None, station_distance=float(r[j]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as f: pickle.dump(S, f)
    q = lambda v: np.percentile(v, [0, 25, 50, 75, 100]).round(2).tolist()
    print(len(S), "scenes; split", {k: int((split_ == k).sum()) for k in ("train", "val", "test")}); print("buildings", q([len(s["buildings"]) for s in S]), "on site", q([s["n_on_site"] for s in S]))
    print("heights", q([b["height"] for s in S for b in s["buildings"]]), "trees", q([len(s["trees"]) for s in S]), "FAR", q([s["far_actual"] for s in S]), "BCR", q([s["bcr_actual"] for s in S]), "with station", sum(s["station"] is not None for s in S))


if __name__ == "__main__": main()
