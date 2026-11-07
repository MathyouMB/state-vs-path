import workdir  # noqa: F401
import pickle, json, glob, os, numpy as np, pandas as pd, collections
from pathlib import Path
import loaders as L, analyze as A
ONBALL={"metrica":{"PASS","SHOT","CARRY"},"skillcorner":{"player_possession"},"idsse":{"PASS","CROSS","SHOT"},"pff":{"PASS","CROSS","SHOT","CARRY","CLEARANCE"},"st":{"PASS","HIGH PASS","CROSS","SHOT","DRIVE","HEADER","GOAL"}}
def carrier(m, lag_s=0.0, raw=False):
    prov=m["provider"]; ev=m["events"]; ev=ev[ev.type.isin(ONBALL[prov])].copy()
    ev["col"]=[A.actor_col(m,r) for r in ev.itertuples()]
    ok1=ok2=ok3=n=0; tm_ok=0
    for p in m["periods"]:
        pid=list(p["pid"]); e=ev[ev.period==p["period"]]
        PL=p["pl_raw"] if raw and "pl_raw" in p else p["pl"]; B=p["ball_raw"] if raw and "ball_raw" in p else p["ball"]
        for r in e.itertuples():
            if r.col not in pid: continue
            f=int(np.searchsorted(p["t"], r.t0+lag_s))
            if f>=len(p["t"]) or np.isnan(B[f,0]): continue
            d=np.hypot(*(PL[f]-B[f]).T)
            if np.all(np.isnan(d)): continue
            j=np.nanargmin(d); a=pid.index(r.col)
            if np.isnan(d[a]): continue
            n+=1; ok1+= (j==a); ok2+= d[a]<=d[j]+1.0; ok3+= d[a]<3.0; tm_ok += (p["team"][j]==p["team"][a])
    return dict(n=n,top1=ok1/max(n,1),top1_pm1m=ok2/max(n,1),actor_within3m=ok3/max(n,1),nearest_team_ok=tm_ok/max(n,1))
def poss_agree(m):
    prov=m["provider"]; out={}
    for p in m["periods"]:
        alive=A.alive_mask(m,p)
        PL=p["pl"]; B=p["ball"]
        d=np.hypot(PL[:,:,0]-B[:,0:1],PL[:,:,1]-B[:,1:2])
        allnan=np.all(np.isnan(d),1)
        d2=np.where(np.isnan(d),1e9,d); j=np.argmin(d2,1); dm=d2[np.arange(len(j)),j]; nt=p["team"][j]
        if prov=="skillcorner":
            lab=np.where(p["poss_grp"]=="home team",0,np.where(p["poss_grp"]=="away team",1,-1))
        elif prov=="idsse":
            bp=p["ball_poss"]; lab=np.where(bp==1,0,np.where(bp==2,1,-1))
        elif prov=="st":
            s=p["ball_status_code"]; lab=np.where(s==1,0,np.where(s==2,1,-1))  # NPZ status: 1 home, 2 away (decoded vs tracker_box ballStatus)
        else: return None
        for thr in (2.0,5.0,1e8):
            m_=(lab>=0)&~allnan&(dm<thr)&alive
            out.setdefault(thr,[]).append(((nt[m_]==lab[m_]).sum(),m_.sum()))
        out.setdefault("lab_cov",[]).append(((lab>=0)[alive].mean()))
    res={}
    for k,v in out.items():
        if k=="lab_cov": res[k]=float(np.mean(v))
        else:
            a=sum(x for x,_ in v); b=sum(y for _,y in v); res[f"nearest_team_agree_lt{k}"]=a/max(b,1); res[f"n_lt{k}"]=b
    # also alternative mapping (swap) for idsse to detect code semantics
    return res
def evpos_vs_ball(m):
    prov=m["provider"]
    if prov not in ("metrica","idsse","skillcorner"): return None
    ev=m["events"]; ev=ev[ev.x0.notna()]
    out={}
    for nm,(sx,sy,off) in {"id":(1,1,(0,0)),"flipy":(1,-1,(0,0)),"flipx":(-1,1,(0,0)),"rot":(-1,-1,(0,0))}.items():
        ds=[]
        for p in m["periods"]:
            e=ev[ev.period==p["period"]]
            for r in e.itertuples():
                f=int(np.searchsorted(p["t"],r.t0))
                if f<len(p["t"]) and not np.isnan(p["ball"][f,0]):
                    ds.append(np.hypot(sx*r.x0-p["ball"][f,0],sy*r.y0-p["ball"][f,1]))
        out[nm]=float(np.median(ds)) if ds else None
    return out
def metrica_nan(m):
    if m["provider"]!="metrica": return None
    ev=m["events"]; res={}
    for p in m["periods"]:
        b=np.isnan(p["ball"][:,0])
        for typ in ("PASS","BALL OUT","BALL LOST","RECOVERY","SET PIECE"):
            e=ev[(ev.period==p["period"])&(ev.type==typ)]
            idx=np.searchsorted(p["t"],e.t0.values).clip(0,len(b)-1)
            res.setdefault(typ,[]).extend(b[idx].tolist())
    return {k:float(np.mean(v)) for k,v in res.items()}
def job(spec):
    kind,arg=spec
    if kind=="pkl": m=pickle.load(open(arg,"rb"))
    elif kind=="metrica_csv": m=L.load_metrica_csv(arg)
    elif kind=="metrica_g3": m=L.load_metrica_g3()
    elif kind=="st": m=L.load_st(arg)
    for p in m["periods"]: A.dedupe(p)
    r=dict(id=m["id"],provider=m["provider"])
    best=None
    r["carrier_lag0"]=carrier(m,0.0)
    r["carrier_lag0.2"]=carrier(m,0.2)
    if m["provider"]=="pff": r["carrier_raw_lag0"]=carrier(m,0.0,raw=True)
    r["poss"]=poss_agree(m); r["evpos"]=evpos_vs_ball(m); r["metrica_nan"]=metrica_nan(m)
    return r
if __name__=="__main__":
    from multiprocessing import Pool
    jobs=[("metrica_csv",1),("metrica_csv",2),("metrica_g3",None)]+[("st",d) for d in sorted(os.listdir(L.RAW+"/soccertrack-v2/gsr"))]
    jobs+=[("pkl",f) for f in sorted(glob.glob("cache/idsse_*.pkl")+glob.glob("cache/sc_*.pkl")+glob.glob("cache/pff_*.pkl"))]
    with Pool(5) as p: res=p.map(job,jobs)
    json.dump(res,open("results_extra.json","w"),default=str)
