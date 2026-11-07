import workdir  # noqa: F401
import pickle,glob,json,os,numpy as np,pandas as pd
from pathlib import Path
import loaders as L, analyze as A, labels as LB
def job(spec):
    kind,arg=spec
    if kind=="pkl": m=pickle.load(open(arg,"rb"))
    elif kind=="metrica_csv": m=L.load_metrica_csv(arg)
    elif kind=="metrica_g3": m=L.load_metrica_g3()
    elif kind=="st": m=L.load_st(arg)
    prov=m["provider"]
    for p in m["periods"]: A.dedupe(p)
    if prov=="pff":
        gid=m["id"].split("_")[1]; evraw,_=A.pff_outs(gid)
        import collections
        outs=collections.defaultdict(list)
        for e in evraw:
            ge=e["gameEvents"]
            if ge["gameEventType"]=="OUT":
                pp=[p for p in m["periods"] if p["period"]==ge["period"]]
                if pp: outs[ge["period"]].append(float(np.interp(e["startTime"],pp[0]["vt"],pp[0]["t"])))
        for p in m["periods"]: p["alive"]=A.pff_alive(m,p,outs)
    out=dict(id=m["id"],provider=prov)
    # (a) speed noise at 0.2s & 1s
    sp={}
    for lab,sec in (("0.2s",0.2),("1s",1.0)):
        vs=[]
        for p in m["periods"]:
            h=max(1,int(round(sec*p["rate"]/2))); PL=p["pl"]
            v=np.hypot(*(PL[2*h:]-PL[:-2*h]).transpose(2,0,1))/(2*h/p["rate"]); vs.append(v[~np.isnan(v)])
        v=np.concatenate(vs); sp[lab]=(float(np.percentile(v,99)),float(np.percentile(v,99.9)),float((v>12).mean()))
    out["speed"]=sp
    # (b) near-ball adequate windows
    tot=0;nb=0;nbd=0
    for p in m["periods"]:
        T=len(p["t"]); rate=p["rate"]; W=int(round(5*rate)); H=int(round(5*rate)); S=int(round(rate))
        alive=A.alive_mask(m,p) if prov!="pff" else p["alive"]
        B=p["ball"]; PL=p["pl"]; Q=p["plq"]
        d=np.hypot(PL[:,:,0]-B[:,0:1],PL[:,:,1]-B[:,1:2])
        n6=((d<15)&(Q==2)).sum(1)
        ok=(~np.isnan(B[:,0]))&(n6>=6)
        cs_ok=A.cumsum0(ok); cs_al=A.cumsum0(alive); cs_b=A.cumsum0(~np.isnan(B[:,0]))
        an=np.arange(W,T-H,S); a0=an-W
        w=(A.win_mean(cs_ok,a0,an)>=0.9)&(A.win_mean(cs_al,a0,an)>=0.95)&(A.win_mean(cs_b,an,an+H)>=0.9)&(A.win_mean(cs_al,an,an+H)>=0.8)
        idx=np.flatnonzero(w); last=-10**9; c=0
        for i in idx:
            if i-last>=10: c+=1; last=i
        nb+=int(w.sum()); nbd+=c; tot+=len(an)
    out["nearball_windows"]=nb; out["nearball_disjoint"]=nbd; out["anchors"]=tot
    # (c) canonical class usable counts by event anchors (obs window coverage like analyze.py, but with near-ball adequacy)
    ev=m["events"].copy(); ev["cls"]=[LB.canon(prov,e) for e in ev.itertuples()]
    ev=ev[ev.cls.notna()]
    cnt={}
    for p in m["periods"]:
        B=p["ball"]; PL=p["pl"]; Q=p["plq"]; rate=p["rate"]; T=len(p["t"]); W=int(round(5*rate))
        alive=A.alive_mask(m,p) if prov!="pff" else p["alive"]
        d=np.hypot(PL[:,:,0]-B[:,0:1],PL[:,:,1]-B[:,1:2]); n6=((d<15)&(Q==2)).sum(1)
        valid=(~np.isnan(PL[:,:,0])); ball_ok=~np.isnan(B[:,0])
        base=ball_ok&(valid.sum(1)>=20)
        near=ball_ok&(n6>=6)
        cb=A.cumsum0(base); cn=A.cumsum0(near); ca=A.cumsum0(alive)
        for r in ev[ev.period==p["period"]].itertuples():
            f=int(np.searchsorted(p["t"],r.t0))
            if f-W<0 or f>=T: key=("edge",); 
            else:
                b=A.win_mean(cb,np.array([f-W]),np.array([f]))[0]>=0.95 and A.win_mean(ca,np.array([f-W]),np.array([f]))[0]>=0.95
                nn=A.win_mean(cn,np.array([f-W]),np.array([f]))[0]>=0.9 and A.win_mean(ca,np.array([f-W]),np.array([f]))[0]>=0.95
                key=("base" if b else "nobase", "near" if nn else "nonear")
            c=cnt.setdefault(r.cls,collections.Counter()) if False else cnt.setdefault(r.cls,{})
            c["total"]=c.get("total",0)+1
            if key[0]!="edge":
                if b: c["base"]=c.get("base",0)+1
                if nn: c["near"]=c.get("near",0)+1
    out["class_usable"]=cnt
    return out
if __name__=="__main__":
    import collections
    from multiprocessing import Pool
    jobs=[("metrica_csv",1),("metrica_csv",2),("metrica_g3",None)]+[("st",d) for d in sorted(os.listdir(L.RAW+"/soccertrack-v2/gsr"))]
    jobs+=[("pkl",f) for f in sorted(glob.glob("cache/idsse_*.pkl")+glob.glob("cache/sc_*.pkl")+glob.glob("cache/pff_*.pkl"))]
    with Pool(6) as p: res=p.map(job,jobs)
    json.dump(res,open("results_extra2.json","w"))
