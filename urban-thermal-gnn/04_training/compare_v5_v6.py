"""Compare the V5-300 and V6 models on every V6 test group (values in degC UTCI).

  simulated MRT : the MRT input comes from the simulation, as in training
  tool MRT      : the MRT input comes from shared/mrt_physics.py, as in the design tool
V5-300 runs with its own features and statistics; its weather input carries the wind of the scene, as in the tool.
test_v5 is also reported without the scenes whose humidity sensor was faulty (rule of script 21): "test_v5 sound".
The wind group holds four designs at 1, 3 and 6 m/s: UTCI has to fall as wind rises.

python compare_v5_v6.py [--v6 checkpoints_v6/best_model.pt]
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np, torch, h5py
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "02_graph_construction"), str(ROOT / "03_model"), str(HERE)]
from dataset import UTCIGraphDataset
from train import build_env_time_seq
from urbangraph import build_model
from shared import EPWData, HourlyClimate, mrt_physics as P, solar_position
import __main__
__main__.EPWData, __main__.HourlyClimate = EPWData, HourlyClimate
SIM = ROOT / "01_data_generation/outputs"; V6 = SIM / "real_simulations_v6"
GROUPS = ("test_v5", "test_nlsc", "test_design", "test_wind")


def humidity_fault(c):
    """Daytime dew point above 30 C, below 16 C or varying by more than 6 C; c: hourly climate of a scene."""
    a = np.log(np.clip(c[:, 1], 1, 100) / 100) + 17.625 * c[:, 0] / (243.04 + c[:, 0]); d = 243.04 * a / (17.625 - a)
    return bool(d.max() > 30 or d.min() < 16 or np.ptp(d) > 6)


def physical_mrt(g, sc, month, site):
    p = g["sensor_pts"][()]; c = g["climate"][()]
    B = [dict(footprint=np.array(b["footprint"].exterior.coords), height=b["height"]) for b in sc["buildings"]]; v = P.view_factors(p, B, sc["trees"])
    out = []
    for t in range(11):
        alt, az = solar_position(*site, 8.0, month, 15, t + 9)
        out.append(P.mrt(g["ta"][t], g["rh"][t], c[t, 5], c[t, 6], alt, v, *P.sun_exposure(p, B, sc["trees"], alt, az), horizontal_ir=float(c[t, 7]))[0])
    return np.array(out).T


def main():
    a = argparse.ArgumentParser(); a.add_argument("--v6", default=str(HERE / "checkpoints_v6/best_model.pt")); a.add_argument("--groups", nargs="*", default=GROUPS); a = a.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; epw = pickle.loads((V6 / "epw_data.pkl").read_bytes()); models = {}
    for name, path in (("V5-300", HERE / "checkpoints_v5_300/best_model.pt"), ("V6", Path(a.v6))):
        ck = torch.load(path, map_location=dev, weights_only=False); m = build_model({"model": {"out_timesteps": 11, "dim_air": 9}}).to(dev); m.load_state_dict(ck["model_state"]); m.eval()
        norm = ck.get("norm_stats")
        if norm is None:
            with h5py.File(SIM / "real_simulations_v5/ground_truth_v5.h5") as h: norm = {k: {q: float(g.attrs[q]) for q in ("mean", "std")} for k, g in h["normalization"].items()}
        models[name] = (m, int(ck.get("feature_version", 5)), norm)
    scenes = {s["scenario_id"]: s for s in pickle.loads((V6 / "scenarios_v6.pkl").read_bytes())}; result, wind = {}, {}
    with h5py.File(V6 / "ground_truth_v6.h5") as h:
        site = h["metadata"].attrs["lat_lon"]; mrt = {}
        for group in a.groups:
            for name, (m, version, norm) in models.items():
                ds = UTCIGraphDataset(str(V6 / "ground_truth_v6.h5"), str(V6 / "scenarios_v6.pkl"), str(V6 / "epw_data.pkl"), split=group, dim_air=9, feature_version=version, norm_stats=norm)
                err = {"simulated MRT": [], "tool MRT": []}; truth = []
                for i, sid in enumerate(ds._ids):
                    g = h[f"scenarios/{sid}"]; month = int(g.attrs["assigned_month"]); d = ds.get(i); y = g["utci"][()].T; truth.append(y.ravel())
                    if sid not in mrt: mrt[sid] = physical_mrt(g, scenes[sid], month, site)
                    if d.env_seq is not None: env, clock = d.env_seq, d.time_seq
                    else:
                        env, clock = build_env_time_seq(epw, ds.sim_hours, month=month); w = np.radians(g["climate"][:, 3])
                        env[:, 2:5] = torch.tensor(np.c_[g["climate"][:, 2] / 8, np.sin(w), np.cos(w)], dtype=env.dtype)
                    st = {r: d[k].edge_index.to(dev) for r, k in (("semantic", ("object", "semantic", "object")), ("contiguity", ("air", "contiguity", "air"))) if hasattr(d[k], "edge_index")}
                    for kind in err:
                        x = d["air"].x.clone()
                        if kind == "tool MRT": x[:, :, 1] = torch.tensor((mrt[sid] - norm["mrt"]["mean"]) / norm["mrt"]["std"], dtype=x.dtype)
                        with torch.no_grad(): u = m(obj_feat=d["object"].x.to(dev), air_feat=x.to(dev), dynamic_edges=d.dynamic_edges, static_edges=st, env_seq=env.to(dev), time_seq=clock.to(dev)).cpu().numpy() * norm["utci"]["std"] + norm["utci"]["mean"]
                        err[kind].append((u - y).ravel())
                        if group == "test_wind": wind.setdefault(f"{name}, {kind}", []).append(float(u.mean())); wind.setdefault("simulation", {})[int(sid)] = float(y.mean())
                parts = {group: list(range(len(truth)))}
                if group == "test_v5": parts["test_v5 sound"] = [i for i, sid in enumerate(ds._ids) if not humidity_fault(h[f"scenarios/{sid}/climate"][()])]
                for part, keep in parts.items():
                  t = np.concatenate([truth[i] for i in keep])
                  for kind, e in err.items():
                    e = np.concatenate([e[i] for i in keep]); r = dict(R2=1 - (e ** 2).mean() / t.var(), RMSE=np.sqrt((e ** 2).mean()), MAE=np.abs(e).mean(), bias=e.mean()); result[f"{part} | {name} | {kind}"] = {k: round(float(v), 3) for k, v in r.items()}
                    print(f"{part:14s} {name:7s} {kind:14s} n={len(keep):3d}", result[f"{part} | {name} | {kind}"], flush=True)
    if wind:
        wind["simulation"] = list(wind["simulation"].values())
        for k, v in wind.items():
            v = np.array(v).reshape(4, 3); wind[k] = v.round(2).tolist(); print(f"UTCI change 1 to 6 m/s, {k:24s}", (v[:, 2] - v[:, 0]).round(2), "falls at every step:", bool((np.diff(v) < 0).all()))
    out = Path(a.v6).with_name("compare_v5_v6.json"); out.write_text(json.dumps(dict(metrics=result, wind=wind), indent=2)); print("saved", out)


if __name__ == "__main__": main()
