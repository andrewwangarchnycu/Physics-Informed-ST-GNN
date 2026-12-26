"""Fair comparison: per-node MLP vs heterogeneous GNN on identical inputs, split, loss and stopping rule.
--mrt est : replace simulated MRT with the closed-form estimate used by the deployed Grasshopper tool.
--mrt sim : original Radiance/EnergyPlus MRT (reference only)."""
import argparse, copy, json, math, pickle, sys, time, __main__
from pathlib import Path
import h5py, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT=Path(__file__).resolve().parent          # .../urban-thermal-gnn/04_training/fair_test
REPO=ROOT.parent.parent                       # .../urban-thermal-gnn
for p in (REPO/'04_training', REPO/'03_model', REPO/'02_graph_construction', REPO, ROOT): sys.path.insert(0, str(p))
from shared import HourlyClimate, EPWData, solar_position
__main__.HourlyClimate, __main__.EPWData = HourlyClimate, EPWData
from dataset import UTCIGraphDataset
from urbangraph import UrbanGraph
from train import build_env_time_seq

ap=argparse.ArgumentParser()
ap.add_argument('--model', choices=['mlp','gnn']); ap.add_argument('--mrt', choices=['est','sim'], default='est')
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--data', default=str(REPO/'01_data_generation'/'outputs'/'real_simulations_v5'))
ap.add_argument('--out', default=str(ROOT/'results')); ap.add_argument('--threads', type=int, default=1)
ap.add_argument('--epochs', type=int, default=200)
a=ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
dev='cuda' if torch.cuda.is_available() else 'cpu'
D=Path(a.data); h5=str(D/'ground_truth_v5.h5'); sc=str(D/'scenarios_v5_subset.pkl'); ew=str(D/'epw_data.pkl')
epw=pickle.load(open(ew,'rb'))

def estimate_mrt(ta, ghi, svf, shadow, alt):   # copied from 06_deployment/geometry_converter.py
    alt=math.radians(max(alt,5.0))
    return ta+(ghi*math.sin(alt)*(1-shadow)+ghi*0.15*svf+ghi*0.10*(1-svf))/100.0

def load(split):
    ds=UTCIGraphDataset(h5, sc, ew, split=split, dim_air=9); st=ds.norm_stats; out=[]
    with h5py.File(h5,'r') as h:
        for i,sid in enumerate(h[f'splits/{split}_ids'][()].tolist()):
            g=ds.get(i)
            if a.mrt=='est':
                s=h[f'scenarios/{sid}']; month=int(s.attrs['assigned_month'])
                clim={c.hour:c for c in epw.get_typical_day(month=month, stat='hottest')}
                ta,sh,svf=s['ta'][()], s['in_shadow'][()].astype(np.float32), s['svf'][()]
                for t,hr in enumerate(ds.sim_hours):
                    c=clim[hr]; alt,_=solar_position(epw.latitude,epw.longitude,epw.timezone,c.month,c.day or 15,hr)
                    m=estimate_mrt(ta[t], float(c.ghi), svf, sh[t], alt)
                    g['air'].x[:,t,1]=torch.from_numpy(((m-st['mrt']['mean'])/st['mrt']['std']).astype(np.float32))
            out.append(g)
    return out, ds

class MLP(nn.Module):                            # identical to V0 in 04_training/ablation.py
    def __init__(s, d=9, h=256, T=11):
        super().__init__(); s.net=nn.Sequential(nn.Linear(d*T,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,T))
    def forward(s, obj, air, *_): return s.net(air.reshape(air.shape[0],-1))

(tr,ds),(va,_),(te,_)=load('train'),load('val'),load('test')
env,tim=build_env_time_seq(epw, ds.sim_hours, month=7); env,tim=env.to(dev),tim.to(dev)
def run(m,g):
    if not hasattr(g,'_dev'):                    # move once: keeps data_ptr stable so fast.py's cache hits (also on GPU)
        static={}
        for k,rel in ((('object','semantic','object'),'semantic'),(('air','contiguity','air'),'contiguity')):
            if hasattr(g[k],'edge_index'): static[rel]=g[k].edge_index.to(dev)
        g._dev=(g['object'].x.to(dev), g['air'].x.to(dev), static, g['air'].y.to(dev))
    o,x,static,_=g._dev
    return fwd(o, x, g.dynamic_edges, static, env, tim)
model=(MLP() if a.model=='mlp' else UrbanGraph(hidden_dim=128,n_rgcn_layers=3,lstm_hidden=256,dim_air=9,out_timesteps=11,dropout=0.1)).to(dev)
from fast import make_forward
fwd=model if a.model=='mlp' else make_forward(model)
opt=torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=10, min_lr=1e-6)
tag=f'{a.model}_{a.mrt}_s{a.seed}'; out=Path(a.out); out.mkdir(exist_ok=True)
def vloss():
    model.eval()
    with torch.no_grad(): return float(np.mean([F.mse_loss(run(model,g), g._dev[3] if hasattr(g,'_dev') else g['air'].y.to(dev)).item() for g in va]))
best,wait,t0=1e9,0,time.time()
for ep in range(1,a.epochs+1):
    model.train(); tl=0
    for g in tr:                                  # fixed order, batch of one graph, as in train.py
        l=F.mse_loss(run(model,g), g._dev[3] if hasattr(g,'_dev') else g['air'].y.to(dev)); opt.zero_grad(); l.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); tl+=l.item()
    v=vloss(); sch.step(v)
    if v<best: best,wait=v,0; torch.save(model.state_dict(), out/f'{tag}.pt')
    else: wait+=1
    print(f'{tag} epoch {ep} train {tl/len(tr):.5f} val {v:.5f} {time.time()-t0:.0f}s', flush=True)
    write_now = wait>=25 or ep==a.epochs or ep%(5 if a.model=="mlp" else 2)==0
    if write_now:                                 # interim test metrics of the best-validation weights
        cur=copy.deepcopy(model.state_dict()); model.load_state_dict(torch.load(out/f'{tag}.pt')); model.eval()
        mu,sd=ds.norm_stats['utci']['mean'],ds.norm_stats['utci']['std']
        with torch.no_grad(): P=[run(model,g).cpu().numpy()*sd+mu for g in te]
        Y=[g['air'].y.numpy()*sd+mu for g in te]; p=np.concatenate([x.ravel() for x in P]); y=np.concatenate([x.ravel() for x in Y])
        r=dict(model=a.model, mrt=a.mrt, seed=a.seed, epochs=ep, finished=bool(wait>=25 or ep==a.epochs),
               R2=float(1-((p-y)**2).sum()/((y-y.mean())**2).sum()), RMSE=float(np.sqrt(((p-y)**2).mean())), MAE=float(np.abs(p-y).mean()), n=int(y.size))
        json.dump(r, open(out/f'{tag}.json','w')); np.savez_compressed(out/f'{tag}_test.npz', *[x.astype(np.float32) for x in P])
        model.load_state_dict(cur)
    if wait>=25: break
