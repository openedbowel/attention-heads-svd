import pickle, json, numpy as np, jax, jax.numpy as jnp
from model import *
R=pickle.load(open('run1.pkl','rb')); p=R['ckpts'][max(R['ckpts'])]; chars=R['chars']
train,val,_=load_corpus('shakespeare.txt')
r=np.random.default_rng(123); ix=r.integers(0,len(val)-N-1,64)
vi=jnp.array(np.stack([val[i:i+N] for i in ix])); vt=jnp.array(np.stack([val[i+1:i+N+1] for i in ix]))
idx,tgt=vi[:32],vt[:32]
ev=jax.jit(lambda o: loss_fn(p,idx,tgt,None,o))
base=float(ev(jnp.zeros(L,dtype=jnp.int32)))
out={'base':base,'zero':[],'uniform':[]}
for l in range(L):
    for nm,code in [('zero',1),('uniform',2)]:
        o=[0]*L; o[l]=code; out[nm].append(float(ev(jnp.array(o,dtype=jnp.int32))))
out['zero_all']=float(ev(jnp.ones(L,dtype=jnp.int32))); out['uniform_all']=float(ev(jnp.full(L,2,dtype=jnp.int32)))
print('baseline',round(base,4)); print('attention removed, per layer',np.round(out['zero'],4),'all',round(out['zero_all'],4)); print('uniform causal, per layer',np.round(out['uniform'],4),'all',round(out['uniform_all'],4))
json.dump(out,open('control_results.json','w'))
# which kinds of characters does each head look at more than usual?
_,attns=forward(p,vi,return_attn=True); toks=np.asarray(vi)
cls={'newline':[chars.index('\n')],'space':[chars.index(' ')],'punct':[chars.index(c) for c in ",.;:!?'-" if c in chars],'uppercase':[i for i,c in enumerate(chars) if c.isupper()]}
fe=json.load(open('spec_results.json'))['per_step'][str(max(R['ckpts']))]['eff']
rows=np.arange(8,N)
def lift(A,ids):
    m=np.isin(toks,ids).astype(float)         # marks the characters of this kind
    obs=(np.asarray(A,dtype=np.float64)[:,:,rows,:]*m[:,None,None,:]).sum(-1).mean((0,2))          # (H,)
    cm=np.cumsum(m,1); exp=(cm[:,rows]/(rows+1)).mean()                                              # share expected with no preference
    return obs/exp
print('\nlift of attention mass on char classes vs uniform expectation (1.0 = no preference)')
for l in range(L):
    for h in range(H):
        print(f'L{l+1}H{h+1} eff={fe[l][h]:6.1f} '+' '.join(f'{k}={lift(attns[l],v)[h]:.2f}' for k,v in cls.items()))
