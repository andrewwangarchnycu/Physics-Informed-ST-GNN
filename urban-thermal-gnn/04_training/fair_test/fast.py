"""Run all T timesteps as one disjoint graph. Same operations and weights as UrbanGraph.forward; only batched."""
import torch
def make_forward(model):
    cache={}
    def fwd(obj, air, dyn, static, env, tim):
        N_obj,(N_air,T)=obj.shape[0],air.shape[:2]; n=N_obj+N_air; key=(air.data_ptr(),N_air)
        if key not in cache:
            per=[model._merge_edges(dyn[t] if t<len(dyn) else {}, static, n, obj.device) for t in range(T)]
            all_={r:torch.cat([per[t][r]+t*n for t in range(T) if r in per[t]],1) for r in set().union(*per)}
            cache[key]=(all_, model._merge_edges(dyn[0] if dyn else {}, static, n, obj.device), air)
        all_,e0,_=cache[key]
        ho=model.obj_encoder(obj)
        ha=model.air_encoder(air.transpose(0,1).reshape(T*N_air,-1)).reshape(T,N_air,-1)
        x=torch.cat([ho.unsqueeze(0).expand(T,-1,-1), ha],1).reshape(T*n,-1)
        h=model.rgcn(x, all_).reshape(T,n,-1)[:,N_obj:].transpose(0,1)
        h0=model.rgcn(torch.cat([ho, model.air_encoder(air[:,0,:])],0), e0)[N_obj:]
        ctx=model.ctx_encoder(env,tim).unsqueeze(0).expand(N_air,-1,-1)
        out=model.lstm(model.fusion(torch.cat([h,ctx],-1)), model.h0_proj(h0))
        return model.head(out[:,-1,:])
    return fwd
