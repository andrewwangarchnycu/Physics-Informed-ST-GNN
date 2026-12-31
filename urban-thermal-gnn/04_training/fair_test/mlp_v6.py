"""Reference for V6: a per-point network without graph, objects or site weather (V0 of ablation.py), trained on
the V6 scenes with the same split, optimiser and stopping rule. Loss: data MSE only.
Scores are RMSE in degC UTCI on the 77 unseen real sites (45 NLSC + the 32 V5 test sites with sound humidity),
with radiant temperature from the simulation and from the tool's estimator (shared/mrt_physics.py).

python mlp_v6.py   writes ../checkpoints_v6/mlp_v6.json
"""
import copy, json, pickle, sys
from pathlib import Path
import h5py, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from compare_v5_v6 import V6, UTCIGraphDataset, humidity_fault, physical_mrt
dev = "cuda" if torch.cuda.is_available() else "cpu"
A = [str(V6 / f) for f in ("ground_truth_v6.h5", "scenarios_v6.pkl", "epw_data.pkl")]


def net(d=9, h=256, T=11): return nn.Sequential(nn.Linear(d * T, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, T))


def main():
    D = {k: UTCIGraphDataset(*A, split=k, dim_air=9) for k in ("train", "val", "test_nlsc", "test_v5")}
    S = {k: [(d["air"].x, d["air"].y) for d in map(ds.get, range(len(ds._ids)))] for k, ds in D.items()}
    st = D["train"].norm_stats; scenes = {s["scenario_id"]: s for s in pickle.loads(Path(A[1]).read_bytes())}; test = []
    with h5py.File(A[0]) as h:
        site = h["metadata"].attrs["lat_lon"]
        for k in ("test_nlsc", "test_v5"):
            for sid, (x, y) in zip(D[k]._ids, S[k]):
                g = h[f"scenarios/{sid}"]
                if humidity_fault(g["climate"][()]): continue
                z = x.clone(); z[:, :, 1] = torch.tensor((physical_mrt(g, scenes[sid], int(g.attrs["assigned_month"]), site) - st["mrt"]["mean"]) / st["mrt"]["std"], dtype=x.dtype); test.append((x, z, y))
    f = lambda x: x.reshape(len(x), -1).to(dev); tr, va = ([(f(x), y.to(dev)) for x, y in S[k]] for k in ("train", "val")); out = []
    for seed in range(3):
        torch.manual_seed(seed); rng = np.random.default_rng(seed); m = net().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=.5, patience=10, min_lr=1e-6); best, wait = 1e9, 0
        for ep in range(1, 201):
            for i in rng.permutation(len(tr)):
                l = F.mse_loss(m(tr[i][0]), tr[i][1]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
            with torch.no_grad(): v = float(torch.stack([F.mse_loss(m(x), y) for x, y in va]).mean())
            sch.step(v)
            if v < best: best, wait, keep = v, 0, copy.deepcopy(m.state_dict())
            else: wait += 1
            if wait >= 20: break
        m.load_state_dict(keep); r = dict(seed=seed, epochs=ep)
        for name, q in (("simulated MRT", 0), ("tool MRT", 1)):
            with torch.no_grad(): e = np.concatenate([(m(f(t[q])).cpu() - t[2]).numpy().ravel() for t in test]) * st["utci"]["std"]
            r[name] = float(np.sqrt((e ** 2).mean()))
        print(r, flush=True); out.append(r)
    res = dict(sites=len(test), seeds=out, mean={k: float(np.mean([r[k] for r in out])) for k in ("simulated MRT", "tool MRT")})
    (HERE.parent / "checkpoints_v6/mlp_v6.json").write_text(json.dumps(res, indent=1)); print(res)


if __name__ == "__main__": main()
