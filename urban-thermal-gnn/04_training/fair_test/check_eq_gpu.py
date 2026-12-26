# Same as check_eq.py, but moves the original-forward inputs to the model's device (works on GPU and CPU).
import runpy,sys,torch,time,tempfile,os
sys.argv=['run.py','--model','gnn','--epochs','0','--out',os.path.join(tempfile.gettempdir(),'eq')]
g=runpy.run_path('run.py'); m=g['model'].eval(); G=g['te'][:3]; env,tim=g['env'],g['tim']; dev=g['dev']
for d in G:
    st={}
    for k,r in ((('object','semantic','object'),'semantic'),(('air','contiguity','air'),'contiguity')):
        if hasattr(d[k],'edge_index'): st[r]=d[k].edge_index.to(dev)
    with torch.no_grad():
        if dev=='cuda': torch.cuda.synchronize()
        t=time.time(); a=m(d['object'].x.to(dev),d['air'].x.to(dev),d.dynamic_edges,st,env,tim)
        if dev=='cuda': torch.cuda.synchronize()
        t1=time.time()-t
        t=time.time(); b=g['run'](m,d)
        if dev=='cuda': torch.cuda.synchronize()
        t2=time.time()-t
    print('max diff',float((a-b).abs().max()),'orig %.3fs batched %.3fs'%(t1,t2), {r for x in d.dynamic_edges for r in x})
