"""Dove sta l'optimum del numero di gemelli, in funzione della taglia n.
Protocollo: per ogni n si calibra il budget per avere ~70% con la catena
singola, poi si cerca R che massimizza i successi a budget fisso."""
import numpy as np, json
exec(open('gemelli.py').read().split('ALPHAS=')[0])

def replicas_budget(J,alpha,budget,R,rng,b0=0.5,b1=5.0):
    n=len(J); betas=np.geomspace(b0,b1,R)
    ms=[rng.choice([-1.0,1.0],n) for _ in range(R)]
    best=min(E(m,J) for m in ms); used=0
    while used<budget:
        for k in range(R):
            if used>=budget: break
            ms[k]=sweep(ms[k],J,betas[k],alpha,rng); used+=1
            e=E(ms[k],J)
            if e<best: best=e
        for k in range(R-1):
            e1,e2=E(ms[k],J),E(ms[k+1],J)
            d=(betas[k]-betas[k+1])*(e1-e2)
            if d>=0 or rng.uniform()<np.exp(d): ms[k],ms[k+1]=ms[k+1],ms[k]
    return best

TRIALS=200
rng=np.random.default_rng(555)
out={}
for n in (10,14,18):
    S=np.array([], dtype=np.float64)
    idx=np.arange(2**n); bits=((idx[:,None]>>np.arange(n))&1)
    S=(bits*2-1).astype(np.float64); del bits, idx
    probs=[make_problem(n,rng) for _ in range(TRIALS)]
    truths=[(-0.5*np.einsum('ki,ij,kj->k',S,J,S)).min() for J in probs]
    del S
    def pct(f): return sum(1 for J,et in zip(probs,truths) if abs(f(J)-et)<1e-9)/TRIALS
    # calibra budget per baseline ~0.70 con catena singola
    lo,hi,T=2,400,None
    while lo<=hi:
        mid=(lo+hi)//2
        if pct(lambda J,m=mid: single(J,0.0,m,rng))<0.70: lo=mid+1
        else: hi=mid-1; T=mid
    T=T or 400
    base=pct(lambda J: single(J,0.0,T,rng))
    Rs=[r for r in (2,3,4,6,8,10,12,16,20) if r<=T]
    curve=[pct(lambda J,R=r: replicas_budget(J,0.0,T,R,rng)) for r in Rs]
    kbest=int(np.argmax(curve))
    out[n]=dict(T=T,base=base,Rs=Rs,curve=curve,Rbest=Rs[kbest],best=curve[kbest])
    print(f"n={n:3d}  budget={T:3d}  singola={base:.0%}")
    print("      R: "+"  ".join(f"{r:4d}" for r in Rs))
    print("      %: "+"  ".join(f"{c:4.0%}" for c in curve))
    print(f"      migliore: R={Rs[kbest]}  ({curve[kbest]:.0%})   R/n = {Rs[kbest]/n:.2f}")
    print(flush=True)
print("riepilogo:")
for n,d in out.items():
    print(f"  n={n:3d}  R*={d['Rbest']:3d}   R*/n={d['Rbest']/n:.2f}   "
          f"{d['base']:.0%} -> {d['best']:.0%}")
json.dump(out,open("optimum_results.json","w"),indent=1,default=float)
