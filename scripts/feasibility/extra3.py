import workdir  # noqa: F401
import pickle,glob,json,collections,numpy as np,analyze as A,labels as LB
def job(f):
    m=pickle.load(open(f,"rb")); prov=m["provider"]
    for p in m["periods"]: A.dedupe(p)
    if prov=="pff":
        gid=m["id"].split("_")[1]; evraw,_=A.pff_outs(gid); outs=collections.defaultdict(list)
        for e in evraw:
            ge=e["gameEvents"]
            if ge["gameEventType"]=="OUT":
                pp=[p for p in m["periods"] if p["period"]==ge["period"]]
                if pp: outs[ge["period"]].append(float(np.interp(e["startTime"],pp[0]["vt"],pp[0]["t"])))
        for p in m["periods"]: p["alive"]=A.pff_alive(m,p,outs)
    ev=m["events"].copy(); ev["cls"]=[LB.canon(prov,e) for e in ev.itertuples()]; ev=ev[ev.cls.notna()]
    res=collections.defaultdict(lambda: collections.Counter()); grid=collections.Counter()
    for p in m["periods"]:
        B=p["ball"]; PL=p["pl"]; Q=p["plq"]; rate=p["rate"]; T=len(p["t"]); W=int(round(5*rate)); H=W
        alive=A.alive_mask(m,p) if prov!="pff" else p["alive"]
        d=np.hypot(PL[:,:,0]-B[:,0:1],PL[:,:,1]-B[:,1:2])
        nn=(d<15).sum(1); no=((d<15)&(Q==2)).sum(1)
        good=(~np.isnan(B[:,0]))&(nn>0)&(no>=0.8*nn)&(Q.shape[1]>0)
        cs=A.cumsum0(good); ca=A.cumsum0(alive); cb=A.cumsum0(~np.isnan(B[:,0]))
        for r in ev[ev.period==p["period"]].itertuples():
            f=int(np.searchsorted(p["t"],r.t0))
            if f-W<0 or f>=T: continue
            ok=A.win_mean(cs,np.array([f-W]),np.array([f]))[0]>=0.9 and A.win_mean(ca,np.array([f-W]),np.array([f]))[0]>=0.95
            res[r.cls]["total"]+=1; res[r.cls]["adequate"]+=int(ok)
        S=int(round(rate)); an=np.arange(W,T-H,S); a0=an-W
        w=(A.win_mean(cs,a0,an)>=0.9)&(A.win_mean(ca,a0,an)>=0.95)&(A.win_mean(cb,an,an+H)>=0.9)&(A.win_mean(ca,an,an+H)>=0.8)
        idx=np.flatnonzero(w); last=-10**9; c=0
        for i in idx:
            if i-last>=10: c+=1; last=i
        grid["anch"]+=len(an); grid["adequate_anchors"]+=int(w.sum()); grid["disjoint"]+=c
    return dict(id=m["id"],provider=prov,cls={k:dict(v) for k,v in res.items()},grid=dict(grid))
if __name__=="__main__":
    from multiprocessing import Pool
    fs=sorted(glob.glob("cache/sc_*.pkl")+glob.glob("cache/pff_*.pkl"))
    with Pool(6) as p: r=p.map(job,fs)
    json.dump(r,open("results_extra3.json","w"))
    agg={}
    for x in r:
        a=agg.setdefault(x["provider"],{"n":0,"grid":collections.Counter(),"cls":collections.defaultdict(collections.Counter)})
        a["n"]+=1; a["grid"].update(x["grid"])
        for c,v in x["cls"].items(): a["cls"][c].update(v)
    for k,a in agg.items(): print(k,a["n"],dict(a["grid"]),{c:dict(v) for c,v in a["cls"].items()})
