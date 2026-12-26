# no-learning baseline: UTCI formula applied to the estimated MRT
import runpy,sys,numpy as np,h5py,pickle,json,__main__
sys.argv=['run.py','--model','mlp','--epochs','0']
g=runpy.run_path('run.py')
from pythermalcomfort.models import utci
epw=g['epw']; ds=g['ds']; st=ds.norm_stats
def val(x,k): return x*st[k]['std']+st[k]['mean']
P=[];Y=[]
for d in g['te']:
    x=d['air'].x.numpy()
    ta,mrt,va,rh=[val(x[:,:,i],k) for i,k in enumerate(['ta','mrt','va','rh'])]
    r=utci(tdb=ta,tr=mrt,v=np.clip(va,0.5,17),rh=rh,limit_inputs=False,round_output=False)
    P.append(np.asarray(r.utci).ravel()); Y.append(val(d['air'].y.numpy(),'utci').ravel())
p=np.concatenate(P);y=np.concatenate(Y)
r=dict(model='formula',mrt='est',R2=float(1-((p-y)**2).sum()/((y-y.mean())**2).sum()),RMSE=float(np.sqrt(((p-y)**2).mean())),MAE=float(np.abs(p-y).mean()),n=int(y.size))
print(r); json.dump(r,open('results/formula.json','w'))
