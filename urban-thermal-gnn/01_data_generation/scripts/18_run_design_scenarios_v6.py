"""Design-site simulations that fill the gaps of V5: optimiser-like massing, 0-60 trees, wind 0.5-8 m/s.

Geometry follows the optimiser's design space (07_optimization/chromosome.py). Each scene is simulated with
the same Radiance/EnergyPlus recipes, materials and grid as V5 (scripts 12-14), but nothing is pruned: every
building and tree the model sees is also in the simulation.

  main set   : 136 scenes, own geometry, month, weather and wind each (96 train / 20 val / 20 test)
  wind set   : 4 geometries x 3 constant wind speeds (1, 3, 6 m/s), all in the test split

python 18_run_design_scenarios_v6.py --workers 8          resumable: finished scenes are skipped
python 18_run_design_scenarios_v6.py --set nlsc            the real sites of script 20 instead (ids 2000+)
Output: outputs/real_simulations_v6/{scenarios_design.pkl, sim/sim_XXXX.npz}
"""
import argparse, importlib.util, math, pickle, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
OUT = ROOT / "01_data_generation/outputs/real_simulations_v6"
IOT = ROOT / "01_data_generation/outputs/real_simulations_v4/site_iot_v4.pkl"
HOURS = list(range(8, 19)); FIRST_ID = 1000; N_MAIN = 136; WIND_TEST = (1.0, 3.0, 6.0)
SETBACK, GAP = 3.0, 4.0


def load(name, file):
    s = importlib.util.spec_from_file_location(name, HERE / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


# ── geometry ────────────────────────────────────────────────────
def star(rng):
    r = rng.uniform(5, 15, 8); a = np.arange(8) * np.pi / 4
    return Polygon(np.c_[r * np.cos(a), r * np.sin(a)])


def bent(rng, u):
    """L or U plan, wing depth 8-12 m."""
    w, d, t = rng.uniform(28, 40), rng.uniform(20, 34), rng.uniform(8, 12)
    p = [(0, 0), (w, 0), (w, d), (w - t, d), (w - t, t), (t, t), (t, d), (0, d)] if u else [(0, 0), (w, 0), (w, t), (t, t), (t, d), (0, d)]
    return translate(Polygon(p), -w / 2, -d / 2)


def massing(rng, kind, W, D):
    site = box(SETBACK, SETBACK, W - SETBACK, D - SETBACK); P = []
    if kind == "rows":                                       # parallel slabs
        t, gap = rng.uniform(9, 15), rng.uniform(8, 20); x0 = rng.uniform(4, 10); y = rng.uniform(4, 8)
        while y + t < D - SETBACK and len(P) < 5:
            P.append(box(x0, y, W - x0, y + t)); y += t + gap
        if rng.random() < .5: P = [rotate(p, 90, origin=(W / 2, D / 2)) for p in P]
        return [p for p in P if site.contains(p)]
    want = int(rng.integers(1, 7)) if kind == "rect" else int(rng.integers(1, 4))
    for _ in range(400):
        if len(P) >= want: break
        if kind == "rect": w, d = rng.uniform(8, 30, 2); g = box(-w / 2, -d / 2, w / 2, d / 2)
        elif kind == "star": g = star(rng)
        else: g = bent(rng, rng.random() < .5)
        g = rotate(g, rng.uniform(0, 180) if rng.random() < .5 else rng.choice([0, 90]), origin=(0, 0))
        g = translate(g, rng.uniform(0, W), rng.uniform(0, D))
        if site.contains(g) and all(g.distance(q) >= GAP for q in P): P.append(g)
    return P


def geometry(rng, kind, n_trees):
    W, D = (80., 80.) if rng.random() < .75 else rng.uniform((50, 50), (100, 90))
    P = []
    while not P: P = massing(rng, kind, W, D)
    ox, oy = (0., 0.) if rng.random() < .5 else (-W / 2, -D / 2)   # tool coordinates start at a corner, V5 at the centre
    fh = float(rng.choice([3.6, 4.5])); solid = unary_union(P); trees, tries = [], 0
    while len(trees) < n_trees and tries < 4000:
        tries += 1; r = rng.uniform(1.5, 5) if len(trees) < 30 else rng.uniform(1.5, 3.2)
        x, y = rng.uniform(r, W - r), rng.uniform(r, D - r)
        if solid.distance(Point(x, y)) < 1 or any(math.dist((x, y), t["pos"]) < .7 * (r + t["radius"]) for t in trees): continue
        trees.append(dict(pos=(x, y), radius=float(r), height=float(rng.uniform(3, 12))))
    trees = [dict(t, pos=(t["pos"][0] + ox, t["pos"][1] + oy)) for t in trees]; B = []
    for p in P:
        p = translate(p, ox, oy); fl = int(rng.integers(1, 13)); c = p.centroid
        B.append(dict(footprint=p, floors=fl, height=fl * fh, centroid=(c.x, c.y), gfa=p.area * fl, coverage=p.area,
                      shape_type="L" if len(p.exterior.coords) > 5 else "rect"))
    site = box(ox, oy, ox + W, oy + D)
    return dict(site_polygon=site, buildings=B, trees=trees, kind=kind, site_lat=24.80, site_lon=120.97,
                far_actual=sum(b["gfa"] for b in B) / site.area, bcr_actual=solid.area / site.area)


def make_scenarios():
    rng = np.random.default_rng(6); n = N_MAIN
    kinds = rng.permutation(np.resize(["rect"] * 9 + ["rows"] * 3 + ["star"] * 3 + ["bent"] * 5, n))
    level = lambda: (rng.permutation(n) + rng.random(n)) / n                     # evenly spread random numbers
    trees = np.round(60 * level() ** 1.3).astype(int); wind = .5 + 7.5 * level(); month = rng.permutation(np.resize([6, 7, 8], n))
    split = rng.permutation(["train"] * 96 + ["val"] * 20 + ["test"] * 20); S = []
    for i in range(n):
        s = geometry(rng, str(kinds[i]), int(trees[i]))
        mode = str(rng.choice(["cwb", "scaled", "constant"], p=[.25, .35, .40]))  # constant = the tool's wind slider
        s.update(assigned_month=int(month[i]), split=str(split[i]), wind_mode=mode, wind_mean=float(wind[i]),
                 wind_from=float(rng.uniform(0, 360)), station=int(rng.integers(0, 300)) if rng.random() < .6 else None)
        S.append(s)
    for kind, nt in (("rect", 0), ("rect", 30), ("rows", 12), ("bent", 50)):
        g = geometry(rng, kind, nt)
        S += [dict(g, assigned_month=7, split="test", wind_mode="constant", wind_mean=v, wind_from=250., station=None, wind_set=True) for v in WIND_TEST]
    for i, s in enumerate(S): s["scenario_id"] = FIRST_ID + i
    return S


def grid(sc, spacing, _build=[]):
    if not _build: _build.append(load("lbt", "03_lbt_batch_runner.py").build_sensor_grid)
    p = _build[0](sc, spacing); solid = unary_union([b["footprint"] for b in sc["buildings"]])
    return p[[solid.distance(Point(*q)) > .2 for q in p]]        # points on a wall line would be simulated as indoors


# ── simulation of one scene ─────────────────────────────────────
def simulate(sid):
    name = "nlsc" if sid >= 2000 else "design"
    sc = next(s for s in pickle.load(open(OUT / f"scenarios_{name}.pkl", "rb")) if s["scenario_id"] == sid)
    b12, e13, r14 = load("b12", "12_build_honeybee_model_v5.py"), load("e13", "13_build_scenario_epw_v5.py"), load("r14", "14_run_lbt_recipe_v5.py")
    b12.prune_scene = lambda s: s; b12.build_sensor_grid = grid
    exe = Path(sys.executable).parent; r14.QB_PATH = str(next(p for p in (exe / "Scripts/queenbee.exe", exe / "queenbee.exe") if p.exists()))
    from ladybug.epw import EPW
    run = Path(tempfile.gettempdir()) / f"v6_{sid}"; shutil.rmtree(run, ignore_errors=True); run.mkdir()
    b12.build_model(sc).to_hbjson(name=f"scene_{sid:04d}", folder=str(run))
    iot = pickle.load(open(IOT, "rb")); st = sc["station"]; own = dict(iot)       # air temperature / humidity of a real station
    for k in ("site_temp_id", "site_rh_id"): own[k] = {sid: iot[k][st] if st is not None else None}
    if sc.get("rh24") is not None:                                                # faulty humidity sensor, see script 21
        own["rh"] = {**iot["rh"], "fixed": {sc["assigned_month"]: sc["rh24"]}}; own["site_rh_id"] = {sid: "fixed"}
    epw, src = e13.build_scenario_epw(EPW(str(e13.TMY_EPW)), sc, own, e13.load_cwb_monthly())
    ws, wd = list(epw.wind_speed.values), list(epw.wind_direction.values)
    idx = [i for i, d in enumerate(epw.wind_speed.datetimes) if d.month == sc["assigned_month"]]
    if sc["wind_mode"] == "scaled":
        f = sc["wind_mean"] / np.mean([ws[i] for i in idx if epw.wind_speed.datetimes[i].hour in HOURS])
        for i in idx: ws[i] = float(np.clip(ws[i] * f, .5, 8))
    if sc["wind_mode"] == "constant":
        for i in idx: ws[i], wd[i] = sc["wind_mean"], sc["wind_from"]
    epw.wind_speed.values, epw.wind_direction.values = ws, wd; epw.save(str(run / f"scene_{sid:04d}.epw"))
    day = [i for i in idx if epw.wind_speed.datetimes[i].day == 15 and epw.wind_speed.datetimes[i].hour in HOURS]
    col = lambda c: [float(c.values[i]) for i in day]
    climate = np.array([col(c) for c in (epw.dry_bulb_temperature, epw.relative_humidity, epw.wind_speed, epw.wind_direction, epw.global_horizontal_radiation,
                                         epw.direct_normal_radiation, epw.diffuse_horizontal_radiation, epw.horizontal_infrared_radiation_intensity)], np.float32).T
    for attempt in range(6):          # recipes started at the same moment can clash over one local port: try again, finished steps are kept
        try: o = r14.run_scenario(sc, run, run, run); break
        except Exception as e:
            print(f"attempt {attempt + 1}: {type(e).__name__} {str(e)[-120:]}", flush=True)
            if attempt == 5: raise
            time.sleep(np.random.uniform(2, 12))
    pts = grid(sc, 4.0); bh, th, _ = r14._static_fields(sc, pts); T, N = o["utci"].shape
    assert (T, N) == (11, len(pts)) and o["svf"].shape == (N,) and all(np.isfinite(o[k]).all() for k in o), "incomplete result"
    assert np.allclose(o["va"][:, 0], climate[:, 2], atol=.02) and np.allclose(o["ta"].mean(1), climate[:, 0], atol=.05), "weather does not match"
    (OUT / "sim").mkdir(exist_ok=True); tmp = OUT / f"sim/part_{sid}.npz"
    np.savez_compressed(tmp, sensor_pts=pts, building_height=bh, tree_height=th, sim_hours=np.array(HOURS), scenario_id=sid, climate=climate,
                        far=sc["far_actual"], bcr=sc["bcr_actual"], assigned_month=sc["assigned_month"], **dict(o, in_shadow=o["in_shadow"].astype(np.uint8)))
    tmp.replace(OUT / f"sim/sim_{sid:04d}.npz"); shutil.rmtree(run, ignore_errors=True)
    print(f"RESULT N={N} trees={len(sc['trees'])} wind={climate[:, 2].mean():.1f} UTCI={o['utci'].mean():.2f} MRT={o['mrt'].mean():.1f}", flush=True)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--workers", type=int, default=8); a.add_argument("--ids", type=int, nargs="*")
    a.add_argument("--one", type=int); a.add_argument("--set", choices=["design", "nlsc"], default="design"); a = a.parse_args()
    if a.one: return simulate(a.one)
    OUT.mkdir(parents=True, exist_ok=True); pkl = OUT / f"scenarios_{a.set}.pkl"
    if a.set == "design" and not pkl.exists(): pickle.dump(make_scenarios(), open(pkl, "wb"))
    ids = a.ids or [s["scenario_id"] for s in pickle.load(open(pkl, "rb"))]
    todo = [i for i in ids if not (OUT / f"sim/sim_{i:04d}.npz").exists()]; logs = OUT / "logs"; logs.mkdir(exist_ok=True); t0 = time.time(); done = []

    def one(i):
        t = time.time()
        with open(logs / f"{i}.log", "w", encoding="utf-8") as f: rc = subprocess.run([sys.executable, __file__, "--one", str(i)], stdout=f, stderr=subprocess.STDOUT).returncode
        line = [l for l in (logs / f"{i}.log").read_text(encoding="utf-8", errors="replace").splitlines() if l.startswith("RESULT")]
        done.append(rc); print(f"[{len(done)}/{len(todo)}] {i} {line[0] if line and rc == 0 else 'FAILED, see log'} {time.time() - t:.0f}s total {(time.time() - t0) / 60:.1f} min", flush=True)
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(one, todo))
    print(f"finished: {done.count(0)} ok, {len(done) - done.count(0)} failed")


if __name__ == "__main__": main()
