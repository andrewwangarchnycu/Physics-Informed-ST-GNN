"""V6 training set: real Hsinchu sites with NLSC measured building heights + design-site scenes (scripts 18, 20).

V5 train / val scenes are left out: most of their building heights were a default value and two thirds of
the sites lie outside Hsinchu. The 45 V5 test scenes stay as a separate test group. V5 files are only read.

Differences from V5 (each removes a mismatch between model input and simulation):
  * V5 scenes list only the 30 buildings / 20 trees that were really simulated (prune_scene).
  * building-shadow edges use the mid-hour sun of the simulation; V5 used a sun one hour early.
  * every scene stores its own hourly weather (`climate`) and wind direction; V5 had one series for all scenes.
  * `shade` is a geometric flag (a building or canopy blocks the sun); `in_shadow` of V5 is almost always 0 by day.
  * normalisation statistics come from the training split only.
`test_v5_ids` is the V5-300 test set; NLSC sites keep 250 m distance from every V5 site.
"""
import importlib.util, json, pickle, shutil, sys
from pathlib import Path
import h5py, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from shared import load_design_day, mean_direction, solar_position
from shared.mrt_physics import beam_blocked, sun_exposure
V5 = ROOT / "01_data_generation/outputs/real_simulations_v5"; V6 = V5.with_name("real_simulations_v6"); HOURS = list(range(8, 19))
LAT, LON = 24.80, 120.97             # site_constraints.yaml; replaced by the weather file's position, which the recipes use


def load(name, file):
    s = importlib.util.spec_from_file_location(name, HERE / file); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


v4, c16 = load("v4", "09_run_real_sim_v4.py"), load("c16", "16_build_dynamic_edge_cache_v5.py")
from ladybug.epw import EPW
loc = EPW(str(next((ROOT / "data/01_raw_epw").glob("*.epw")))).location; LAT, LON = loc.latitude, loc.longitude
cwb = v4.load_cwb_monthly(); day = {m: {h.hour: h for h in load_design_day(m)} for m in (6, 7, 8)}
sun = lambda m: np.array([[getattr(day[m][h], k) for k in ("ghi", "dni", "dhi", "horizontal_ir")] for h in HOURS], np.float32)
FIELDS = ("sensor_pts", "ta", "mrt", "va", "rh", "utci", "svf", "in_shadow", "building_height", "tree_height")

R, S, split = {}, [], {k: [] for k in ("train", "val", "test_v5", "test_nlsc", "test_design", "test_wind")}
with h5py.File(V5 / "ground_truth_v5.h5") as h:
    for sc in pickle.load(open(V5 / "scenarios_v5_subset.pkl", "rb")):
        i = sc["scenario_id"]
        if i not in set(h["splits/test_ids"][()].tolist()): continue
        g = h[f"scenarios/{i}"]; m = int(g.attrs["assigned_month"]); r = {k: g[k][()] for k in FIELDS}
        r["climate"] = np.c_[r["ta"].mean(1), r["rh"].mean(1), r["va"].mean(1), [cwb[m][x]["wd"] for x in HOURS], sun(m)].astype(np.float32)
        r["attrs"] = dict(g.attrs, source="v5"); R[i] = r
        sc = v4.prune_scene(sc); sc["buildings"] = [dict(b, shape_type="L" if len(b["footprint"].exterior.coords) > 5 else "rect") for b in sc["buildings"]]; S.append(sc)
    split["test_v5"] += h["splits/test_ids"][()].tolist()
missing = []
for sc in pickle.load(open(V6 / "scenarios_design.pkl", "rb")) + pickle.load(open(V6 / "scenarios_nlsc.pkl", "rb")):
    i = sc["scenario_id"]; f = V6 / f"sim/sim_{i:04d}.npz"
    if not f.exists(): missing.append(i); continue
    z = np.load(f); r = {k: z[k] for k in FIELDS + ("climate",)}; m = sc["assigned_month"]
    assert np.allclose(r["climate"][:, 4:], sun(m), atol=.6), f"sun data of scene {i} differ from the design day"
    r["attrs"] = dict(far=sc["far_actual"], bcr=sc["bcr_actual"], assigned_month=m, n_nodes=len(r["sensor_pts"]), n_timesteps=11, source="nlsc" if i >= 2000 else "design")
    R[i] = r; S.append(sc); split["test_wind" if sc.get("wind_set") else {"test": "test_nlsc" if i >= 2000 else "test_design"}.get(sc["split"], sc["split"])].append(i)
if missing: print("WARNING, not simulated yet:", missing)

norm = {k: (float(np.mean(x)), float(np.std(x))) for k in ("ta", "mrt", "va", "rh", "utci") for x in [np.concatenate([R[i][k].ravel() for i in split["train"]])]}
with h5py.File(V6 / "ground_truth_v6.h5", "w") as h, h5py.File(V6 / "dynamic_edge_cache.h5", "w") as c:
    h.create_dataset("metadata/sim_hours", data=np.array(HOURS, np.int32)); h["metadata"].attrs["climate_columns"] = "ta, rh, wind speed, wind from (deg), ghi, dni, dhi, horizontal infrared"
    h["metadata"].attrs["lat_lon"] = (LAT, LON)
    for k, (a, b) in norm.items(): h.create_group(f"normalization/{k}").attrs.update(mean=a, std=b)
    for k, v in split.items(): h[f"splits/{k}_ids"] = np.array(sorted(v), np.int32)
    h["splits/test_ids"] = np.array(sorted(split["test_v5"] + split["test_nlsc"] + split["test_design"] + split["test_wind"]), np.int32)
    c["wind_dir"] = np.array([mean_direction([cwb[m][x]["wd"] for m in cwb]) for x in HOURS], np.float32)   # only for feature version 5
    for sc in S:
        i = sc["scenario_id"]; r = R[i]; g = h.create_group(f"scenarios/{i}"); g.attrs.update(r["attrs"]); p = r["sensor_pts"]
        for k, v in r.items():
            if k != "attrs": g.create_dataset(k, data=v, compression="gzip")
        suns = [solar_position(LAT, LON, 8.0, sc["assigned_month"], 15, t + 1) for t in HOURS]; B = [dict(footprint=np.array(b["footprint"].exterior.coords), height=b["height"]) for b in sc["buildings"]]
        g.create_dataset("shade", data=np.stack([beam_blocked(*sun_exposure(p, B, sc["trees"], *q)) for q in suns]).astype(np.uint8), compression="gzip")
        e = c.create_group(f"scenarios/{i}"); e["wind_dir"] = r["climate"][:, 3]
        sh = np.stack([c16.shadow_src_for_hour(p, sc["buildings"], *q) for q in suns])
        e.create_dataset("shadow_src", data=sh, compression="gzip"); e.create_dataset("veg_src", data=np.tile(c16.veg_src_static(p, sc["trees"]), (11, 1)), compression="gzip")
pickle.dump(S, open(V6 / "scenarios_v6.pkl", "wb")); shutil.copy(V5 / "epw_data.pkl", V6 / "epw_data.pkl")
info = dict(n_scenarios=len(R), split={k: len(v) for k, v in split.items()}, not_simulated=missing, normalization={k: dict(mean=round(a, 4), std=round(b, 4)) for k, (a, b) in norm.items()},
            wind_range=[float(min(r["va"].min() for r in R.values())), float(max(r["va"].max() for r in R.values()))])
(V6 / "dataset_summary_v6.json").write_text(json.dumps(info, indent=2), encoding="utf-8"); print(json.dumps(info))
