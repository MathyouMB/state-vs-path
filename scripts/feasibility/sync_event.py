import workdir  # noqa: F401
import pickle,glob,json,os,numpy as np,pandas as pd
from pathlib import Path
import loaders as L, analyze as A, extra as X
def job(spec):
    kind,arg=spec
    if kind=="pkl": m=pickle.load(open(arg,"rb"))
    elif kind=="metrica_csv": m=L.load_metrica_csv(arg)
    elif kind=="metrica_g3": m=L.load_metrica_g3()
    elif kind=="st": m=L.load_st(arg)
    for p in m["periods"]: A.dedupe(p)
    prov=m["provider"]; ev=m["events"]; ev=ev[ev.type.isin(X.ONBALL[prov])].copy(); ev["col"]=[A.actor_col(m,r) for r in ev.itertuples()]
    lags=np.arange(-2.0,2.001,0.1); rows=[]
    for p in m["periods"]:
        pid=list(p["pid"]); e=ev[ev.period==p["period"]]
        for r in e.itertuples():
            if r.col not in pid: continue
            a=pid.index(r.col); ds=[]
            for lg in lags:
                f=int(np.searchsorted(p["t"],r.t0+lg))
                if f<len(p["t"]) and not np.isnan(p["ball"][f,0]) and not np.isnan(p["pl"][f,a,0]): ds.append(np.hypot(*(p["pl"][f,a]-p["ball"][f])))
                else: ds.append(np.nan)
            ds=np.array(ds)
            if np.all(np.isnan(ds)): continue
            k=int(np.nanargmin(ds)); rows.append((lags[k],ds[k],ds[20]))
    d=np.array(rows)
    return dict(id=m["id"],provider=prov,n=len(d),med_best_lag=float(np.median(d[:,0])),mad_best_lag=float(np.median(np.abs(d[:,0]-np.median(d[:,0])))),frac_best_within_0p2s=float((np.abs(d[:,0]-np.median(d[:,0]))<=0.2).mean()),
        frac_best_dist_lt1p5=float((d[:,1]<1.5).mean()),frac_lag0_dist_lt1p5=float((d[:,2]<1.5).mean()),frac_lag0_dist_lt3=float((d[:,2]<3).mean()),frac_abs_best_lag_gt1=float((np.abs(d[:,0])>1.0).mean()))
if __name__=="__main__":
    from multiprocessing import Pool
    jobs=[("metrica_csv",1),("metrica_csv",2),("metrica_g3",None)]+[("st",d) for d in sorted(os.listdir(L.RAW+"/soccertrack-v2/gsr"))]
    jobs+=[("pkl",f) for f in sorted(glob.glob("cache/idsse_*.pkl")+glob.glob("cache/sc_*.pkl")+glob.glob("cache/pff_*.pkl"))]
    with Pool(6) as p: res=p.map(job,jobs)
    json.dump(res,open("results_sync.json","w"))
    d=pd.DataFrame(res); print(d.groupby("provider").mean(numeric_only=True).round(3).T)
