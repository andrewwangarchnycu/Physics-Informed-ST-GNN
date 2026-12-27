"""Calibrate the material parameters of shared/mrt_physics.py on the V5 training split and report the held-out error.

python fit_mrt_physics.py   ->  shared/mrt_params.json
Weather and sun are those of the simulations: the 15th of each scene's month in the regional EPW.
"""
import json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py, numpy as np
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
from shared import mrt_physics as P
D = REPO / "01_data_generation/outputs/real_simulations_v5"
EPW_FILE = next((REPO / "data/01_raw_epw").glob("*.epw"))
HOURS = range(8, 19); NAMES = list(P.PARAMS)


def solar(offset):
    from ladybug.epw import EPW
    from ladybug.sunpath import Sunpath
    w = EPW(str(EPW_FILE)); sp = Sunpath.from_location(w.location); out = {}
    for i, d in enumerate(w.dry_bulb_temperature.datetimes):
        if d.month in (6, 7, 8) and d.day == 15 and d.hour in HOURS:
            s = sp.calculate_sun(d.month, 15, d.hour + offset)
            out[d.month, d.hour] = (s.altitude, s.azimuth, w.direct_normal_radiation[i], w.diffuse_horizontal_radiation[i], w.horizontal_infrared_radiation_intensity[i])
    return out


def pruned(sc):
    """The 30 nearest buildings and 20 nearest trees: what the simulation contained."""
    B = sc["buildings"]
    if len(B) > 30: B = sorted(B, key=lambda b: b["footprint"].centroid.x ** 2 + b["footprint"].centroid.y ** 2)[:30]
    T = sorted(sc["trees"], key=lambda t: t["pos"][0] ** 2 + t["pos"][1] ** 2)[:20]
    return ([dict(footprint=list(b["footprint"].exterior.coords[:-1]), height=max(3.0, float(b["height"]))) for b in B if b["footprint"].area >= 4],
            [dict(x=t["pos"][0], y=t["pos"][1], radius=float(t.get("radius", t["height"] * 0.4)), height=float(t["height"])) for t in T])


def geometry(job):
    pts, B, T, suns = job
    return P.view_factors(pts, B, T), [P.sun_exposure(pts, B, T, s[0], s[1]) for s in suns]


def load(ids, scen, sol):
    with h5py.File(D / "ground_truth_v5.h5") as h:
        data = [{**{k: h[f"scenarios/{i}/{k}"][()] for k in ("sensor_pts", "ta", "rh", "va", "mrt", "utci", "svf", "in_shadow")}, "month": int(h[f"scenarios/{i}"].attrs["assigned_month"])} for i in ids]
    for d, i in zip(data, ids): d["suns"] = [sol[d["month"], t] for t in HOURS]; d["B"], d["T"] = pruned(scen[i])
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        for d, (v, e) in zip(data, ex.map(geometry, [(d["sensor_pts"], d["B"], d["T"], d["suns"]) for d in data], chunksize=4)): d["views"], d["sun"] = v, e
    return data


def predict(d, p, part=0):
    return np.stack([P.mrt(d["ta"][t], d["rh"][t], s[2], s[3], s[0], d["views"], *d["sun"][t], params=p, horizontal_ir=s[4])[part] for t, s in enumerate(d["suns"])])


def residual(data, p): return np.concatenate([(predict(d, p) - d["mrt"]).ravel() for d in data])


def fit(data):
    from scipy.optimize import least_squares
    lo, hi = (np.array([P.PARAMS[n][k] for n in NAMES]) for k in (1, 2))
    r = least_squares(lambda x: residual(data, dict(zip(NAMES, x))), [P.PARAMS[n][0] for n in NAMES], bounds=(lo, hi), x_scale=hi - lo, loss="soft_l1", f_scale=3.0)
    return {n: round(float(v), 5) for n, v in zip(NAMES, r.x)}


if __name__ == "__main__":
    scen = {int(s["scenario_id"]): s for s in pickle.load(open(D / "scenarios_v5_subset.pkl", "rb"))}
    with h5py.File(D / "ground_truth_v5.h5") as h: tr, te = ([int(i) for i in h[f"splits/{k}_ids"][()]] for k in ("train", "test"))
    # EPW values are hourly averages; the sun is taken where it reproduces the simulated shade best
    best = None
    for off in (0.0, 0.5):
        data = load(tr[::6], scen, solar(off)); p = fit(data); e = float(np.sqrt((residual(data, p) ** 2).mean())); print("sun offset", off, "train RMSE", round(e, 3), p, flush=True)
        if best is None or e < best[0]: best = (e, off)
    off = best[1]; train = load(tr, scen, solar(off)); p = fit(train[::2]); test = load(te, scen, solar(off))
    r = residual(test, p); y = np.concatenate([d["mrt"].ravel() for d in test])
    rep = dict(test_RMSE=round(float(np.sqrt((r ** 2).mean())), 3), test_bias=round(float(r.mean()), 3), test_R2=round(float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4), n=int(y.size))
    json.dump(dict(params=p, sun_offset_h=off, bounds={n: P.PARAMS[n][1:] for n in NAMES}, report=rep), open(REPO / "shared/mrt_params.json", "w"), indent=1); print(p, rep)
