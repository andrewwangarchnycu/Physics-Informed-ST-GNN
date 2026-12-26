import runpy,sys,torch,time
sys.argv=['run.py','--model','gnn','--epochs','0','--out','/tmp/eq']
g=runpy.run_path('run.py'); m=g['model'].eval(); G=g['te'][:3]; env,tim=g['env'],g['tim']
for d in G:
    st={}
    for k,r in ((('object','semantic','object'),'semantic'),(('air','contiguity','air'),'contiguity')):
        if hasattr(d[k],'edge_index'): st[r]=d[k].edge_index
    with torch.no_grad():
        t=time.time(); a=m(d['object'].x,d['air'].x,d.dynamic_edges,st,env,tim); t1=time.time()-t
        t=time.time(); b=g['run'](m,d); t2=time.time()-t
    print('max diff',float((a-b).abs().max()),'orig %.3fs batched %.3fs'%(t1,t2), {r for x in d.dynamic_edges for r in x})
